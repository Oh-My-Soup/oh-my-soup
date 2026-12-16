/**
 * Regression for https://github.com/can1357/oh-my-pi/issues/1606
 *
 * Tearing down a tiny model in a Worker thread used to run native
 * destructors in the CLI's address space and crash Bun on Windows.
 * Keep inference in a detached process with a per-model IPC endpoint:
 * the CLI should only own the connection, not the model.
 */
import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { WORKER_CONNECTION_CLOSED } from "@oh-my-soup/pi-coding-agent/subprocess/shared-worker";
import {
	connectTinyWorker,
	nativeLaunch,
	smokeTestTinyTitleWorker,
} from "@oh-my-soup/pi-coding-agent/tiny/title-client";

describe("issue #1606 — tiny model lives in an isolated process", () => {
	it("ping/pongs through the spawned worker process and tears it down cleanly", async () => {
		await smokeTestTinyTitleWorker({ timeoutMs: 15_000 });
	}, 30_000);

	it("surfaces the worker going away so in-flight callers don't await forever, but not our own terminate()", async () => {
		// The worker exits on `shutdown` exactly like an idle exit, an OOM kill,
		// or an operator `kill -9` would look to us: the socket closes. That MUST
		// fault callers via the `onError` channel — an earlier fix swallowed
		// unexpected exits and left `TinyTitleClient.#pending` hanging forever —
		// while a `terminate()` we issued ourselves MUST NOT.
		const runtimeDir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-tiny-1606-"));
		try {
			const launch = nativeLaunch("lfm2.5-230m", {});
			const quiet = await connectTinyWorker(launch, "lfm2.5-230m", runtimeDir);
			let quietErrors = 0;
			quiet.onError(() => {
				quietErrors += 1;
			});
			await quiet.terminate();

			const noisy = await connectTinyWorker(launch, "lfm2.5-230m", runtimeDir);
			const { promise, resolve } = Promise.withResolvers<Error>();
			noisy.onError(resolve);
			noisy.send({ type: "shutdown", id: "1" });
			const error = await promise;

			expect(error.message).toStartWith(WORKER_CONNECTION_CLOSED);
			expect(quietErrors).toBe(0);
		} finally {
			await fs.rm(runtimeDir, { recursive: true, force: true });
		}
	}, 30_000);
});
