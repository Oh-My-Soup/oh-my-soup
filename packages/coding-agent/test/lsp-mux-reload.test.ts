import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { ipcEndpoint } from "@oh-my-soup/pi-natives";
import { getDaemonRuntimeDir, TempDir } from "@oh-my-soup/pi-utils";
import { canonicalProjectDir } from "../src/daemon/paths";
import * as lspClient from "../src/lsp/client";
import { LspMuxServer } from "../src/lsp/mux/server";
import type { ServerConfig } from "../src/lsp/types";
import { stopServiceThread } from "../src/subprocess/service-thread";

const fixturePath = path.join(import.meta.dir, "fixtures", "fake-lsp-server.ts");

function isRunning(pid: number): boolean {
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
}

async function waitForProcessExit(pid: number, timeoutMs: number): Promise<boolean> {
	// The mux stops servers asynchronously; poll with a wall-clock bound far below its 5-minute idle linger.
	const deadline = Date.now() + timeoutMs;
	while (Date.now() < deadline) {
		if (!isRunning(pid)) return true;
		await Bun.sleep(25);
	}
	return !isRunning(pid);
}

describe("lsp reload through the shared mux", () => {
	const config: ServerConfig = {
		command: process.execPath,
		args: ["run", fixturePath],
		fileTypes: [".ts"],
		rootMarkers: [],
	};
	let tempDir: TempDir;
	let runtimeDir: string;
	let endpoint: string;
	let shared: { release(): void };

	beforeEach(async () => {
		tempDir = await TempDir.create("@oms-lsp-mux-reload-");
		runtimeDir = getDaemonRuntimeDir(await canonicalProjectDir(tempDir.path()));
		endpoint = ipcEndpoint(runtimeDir, "lsp-mux");
		shared = lspClient.holdSharedLsp(true);
	});

	afterEach(async () => {
		shared.release();
		await lspClient.shutdownAll();
		await stopServiceThread(endpoint);
		await fs.rm(runtimeDir, { recursive: true, force: true });
		await tempDir.remove();
	});

	it("hosts the mux in this process and reaps its idle server when the worker stops", async () => {
		const client = await lspClient.getOrCreateClient(config, tempDir.path());
		expect(client.proc.sharedMux).toBe(true);
		const serverPid = client.proc.pid;
		if (serverPid === undefined) throw new Error("mux handshake reported no server pid");
		expect(await lspClient.sendRequest(client, "test/state", null)).toMatchObject({ processId: process.pid });
		await lspClient.shutdownAll();
		expect(isRunning(serverPid)).toBe(true);
		await stopServiceThread(endpoint);
		expect(isRunning(serverPid)).toBe(false);
	}, 15_000);

	it("stops the server of a superseded shared client instead of leaving it idle in the mux", async () => {
		const mux = new LspMuxServer();
		try {
			await mux.listen(endpoint);
			const client = await lspClient.getOrCreateClient(config, tempDir.path());
			expect(client.proc.sharedMux).toBe(true);
			expect(mux.serverKeys).toHaveLength(1);
			const serverPid = client.proc.pid;
			if (serverPid === undefined) throw new Error("mux handshake reported no server pid");
			expect(isRunning(serverPid)).toBe(true);

			const reloaded: ServerConfig = { ...config, initOptions: { reloaded: true } };
			expect(await lspClient.shutdownStaleClients(tempDir.path(), [reloaded])).toEqual([process.execPath]);
			expect(await waitForProcessExit(serverPid, 3_000)).toBe(true);
		} finally {
			await mux.shutdown();
		}
	}, 15_000);
});
