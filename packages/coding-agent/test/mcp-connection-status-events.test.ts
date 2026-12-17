import { expect, it } from "bun:test";
import { MCPManager } from "@oh-my-soup/pi-coding-agent/mcp/manager";
import type { McpConnectionStatusEvent } from "@oh-my-soup/pi-coding-agent/mcp/startup-events";
import { TempDir } from "@oh-my-soup/pi-utils";

it("reports connecting, success, and failure from discovered servers, with the failure's source path", async () => {
	using dir = TempDir.createSync("oms-mcp-status-");
	const manager = new MCPManager(dir.path());
	const events: McpConnectionStatusEvent[] = [];
	const sourcePath = dir.join(".codex", "config.toml");
	try {
		const result = await manager.connectServers(
			{
				alpha: {
					type: "stdio",
					command: process.execPath,
					args: [`${import.meta.dir}/fixtures/many-tools-mcp.ts`],
				},
				invalid: { type: "stdio", command: "" },
				missing: { type: "stdio", command: dir.join("missing-mcp-server") },
			},
			{ missing: { provider: "codex", providerName: "Codex", path: sourcePath, level: "project" } },
			event => events.push(event),
			0, // Wait for every fixture to settle.
		);
		const invalid = 'Server "invalid": stdio server requires "command" field';
		const missing = result.errors.get("missing") ?? "";
		expect(result.connectedServers).toEqual(["alpha"]);
		expect(result.errors.get("invalid")).toBe(invalid);
		// The spawn error wording is platform- and runtime-specific; the event must carry it verbatim.
		expect(missing).not.toBe("");
		expect(events[0]).toEqual({ type: "connecting", serverNames: ["alpha", "invalid", "missing"] });
		expect(events).toHaveLength(4);
		expect(events.slice(1)).toEqual(
			expect.arrayContaining([
				{ type: "connected", serverName: "alpha" },
				{ type: "failed", serverName: "invalid", error: invalid },
				{ type: "failed", serverName: "missing", error: missing, sourcePath },
			]),
		);
	} finally {
		await manager.disconnectAll();
	}
});
