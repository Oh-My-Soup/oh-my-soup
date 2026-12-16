import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { EnvironmentTool, resolveToolEnvironment } from "@oh-my-soup/pi-coding-agent/tools/insight/environment";
import { discoverToolchain } from "@oh-my-soup/pi-coding-agent/tools/insight/toolchain";
import { TempDir } from "@oh-my-soup/pi-utils";

function session(): ToolSession {
	return {
		cwd: process.cwd(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		getEnabledToolNames: () => ["environment"],
		settings: Settings.isolated(),
	};
}

describe("environment", () => {
	it("rejects noncanonical, unsupported and parameterized handles before discovery", async () => {
		const owner = session();
		for (const handle of [
			"node",
			"env://",
			"env://java",
			"env://NODE",
			"env://node\n",
			"env://node?PATH=x",
			"env://rust/../node",
		]) {
			await expect(resolveToolEnvironment(owner, handle)).rejects.toThrow("Expected an environment handle");
		}
	});

	it("checks the consuming session's current builtin grant and plan state", async () => {
		const owner = session();
		owner.getEnabledToolNames = () => ["bash"];
		await expect(resolveToolEnvironment(owner, "env://node")).rejects.toThrow("must be enabled");
		owner.getEnabledToolNames = () => ["environment"];
		owner.getToolSources = () => ({ environment: "extension" });
		await expect(resolveToolEnvironment(owner, "env://node")).rejects.toThrow("must be enabled");
		owner.getPlanModeState = () => ({ enabled: true, planFilePath: "plan.md" });
		await expect(resolveToolEnvironment(owner, "env://node")).rejects.toThrow("plan mode");
		const tool = new EnvironmentTool(owner);
		expect(tool.approval).toBe("exec");
		await expect(tool.execute("inspect", { action: "inspect", toolchain: "node" })).rejects.toThrow("plan mode");
	});

	it("reports missing tools against an isolated search path; never copies credentials or relative paths", async () => {
		await using dir = await TempDir.create("environment-empty-");
		const env = { PATH: [".", dir.absolute(), "bin"].join(path.delimiter), API_KEY: "private" };
		const discovery = await discoverToolchain("rust", undefined, env);
		expect(discovery.missing).toEqual(["rustc", "cargo"]);
		expect(discovery.tools.size).toBe(0);
		expect(discovery.overrides).toEqual({ PATH: dir.absolute() });
		expect(env.PATH).toStartWith(`.${path.delimiter}`);
	});

	it("discovers the running Bun installation without executing probes or sharing mutable overrides", async () => {
		const PATH = path.dirname(process.execPath);
		const first = await discoverToolchain("node", undefined, { PATH });
		expect(first.tools.get("bun")).toBeDefined();
		first.overrides.PATH = "changed";
		const second = await discoverToolchain("node", undefined, { PATH });
		expect(second.overrides).toEqual({ PATH });
	});

	it.skipIf(process.platform === "win32")("does not issue a Windows handle on unsupported hosts", async () => {
		const owner = session();
		const tool = new EnvironmentTool(owner);
		const report = await tool.execute("resolve", { action: "resolve", toolchain: "rust-msvc" });
		expect(report.isError).toBe(true);
		expect(JSON.stringify(report.content)).not.toContain("env://");
		await expect(resolveToolEnvironment(owner, "env://rust-msvc")).rejects.toThrow("requires Windows");
	});
});
