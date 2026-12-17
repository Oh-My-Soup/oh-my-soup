import { afterAll, afterEach, describe, expect, it } from "bun:test";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { CustomTool } from "@oh-my-soup/pi-coding-agent/extensibility/custom-tools/types";
import type { CreateAgentSessionOptions } from "@oh-my-soup/pi-coding-agent/sdk";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { LeanSessionKit } from "./helpers/sdk-lean-session";

const customTool = (name: string, extra: Partial<CustomTool> = {}) =>
	({
		name,
		label: name,
		description: name,
		parameters: { type: "object", properties: {} },
		execute: async () => ({ content: [] }),
		...extra,
	}) as CustomTool;
const mcpShaped = (name: string, extra: Partial<CustomTool> = {}) =>
	customTool(name, { mcpServerName: "test", mcpToolName: "search", ...extra });
const rpcTool = (name: string): AgentTool => ({
	name,
	label: name,
	description: "Search RPC host data",
	parameters: type({}),
	loadMode: "discoverable",
	execute: async () => ({ content: [] }),
});
const deviceNames = (session: AgentSession) => session.getXdevToolEntries().map(entry => entry.name);
const commandNames = (session: AgentSession) => session.getToolCommandEntries().map(entry => entry.name);
/** The opt-in command mount: tools become bash commands only while `xd://` devices are off. */
const COMMAND_MOUNT = { "tools.commands": true, "tools.xdev": false } as const;

function specializedToolsPolicy(session: AgentSession): string {
	const rendered = session.systemPrompt.join("\n");
	const start = rendered.indexOf("# Specialized Tools");
	const end = rendered.indexOf("\n# Exploration", start);
	if (start < 0 || end < 0) throw new Error("Expected the specialized-tools policy section");
	return rendered.slice(start, end);
}

// Regression for issue #5305: image-gen is registered as a custom tool, and custom tools are force-activated
// regardless of the `toolNames` filter. Before the fix, `generate_image` survived `--no-tools` (an empty
// `toolNames`), any explicit whitelist that omitted it, and had no `generate_image.enabled` settings toggle.
describe("generate_image tool gating", () => {
	const kit = new LeanSessionKit("pi-generate-image-gating-");
	afterEach(() => kit.disposeSessions());
	afterAll(() => kit[Symbol.asyncDispose]());

	const start = (options: Partial<CreateAgentSessionOptions> = {}) =>
		kit.start({
			rules: [],
			workspaceTree: { rootPath: kit.dir.path(), rendered: "", truncated: false, totalLines: 0, agentsMdFiles: [] },
			skipPythonPreflight: undefined,
			...options,
		});
	const explicit = (toolNames: string[], customTools: CustomTool[], settings: Record<string, unknown> = {}) =>
		start({ settings: Settings.isolated({ "plan.enabled": false, ...settings }), toolNames, customTools });

	it.each<{ lane: string; setting?: boolean; toolNames: string[]; active: boolean }>([
		{ lane: "a whitelist omitting it", setting: undefined, toolNames: ["read"], active: false },
		{ lane: "--no-tools (empty whitelist)", setting: undefined, toolNames: [], active: false },
		{ lane: "generate_image.enabled=false", setting: false, toolNames: ["read", "generate_image"], active: false },
		{ lane: "an explicit, enabled request", setting: true, toolNames: ["read", "generate_image"], active: true },
	])("activates generate_image top-level under $lane: $active", async ({ setting, toolNames, active }) => {
		const settings = Settings.isolated(setting === undefined ? {} : { "generate_image.enabled": setting });
		const session = await start({ settings, toolNames });
		expect(session.getActiveToolNames().includes("generate_image")).toBe(active);
	});

	it("exposes generate_image as an xd:// device (not top-level) in a default session", async () => {
		// Default session (no explicit --tools) with tools.xdev on: image-gen is a discoverable custom tool,
		// so it mounts as an xd:// device instead of shipping its schema top-level.
		const session = await start({ settings: Settings.isolated({ "generate_image.enabled": true }) });
		expect(session.getActiveToolNames()).not.toContain("generate_image");
		expect(deviceNames(session)).toContain("generate_image");
		expect(commandNames(session)).not.toContain("generate_image");
	});

	it("mounts ambient tools across runtime selection with a device-only write", async () => {
		const session = await explicit(["read"], [customTool("ambient_search")]);
		expect(session.getActiveToolNames()).toEqual(expect.arrayContaining(["read", "write"]));
		expect(session.getActiveToolNames()).not.toContain("ambient_search");
		expect(deviceNames(session)).toContain("ambient_search");
		expect(specializedToolsPolicy(session)).not.toContain("`write`");

		await session.setActiveToolsByName(session.getEnabledToolNames());

		const write = session.getToolByName("write");
		expect(write).toBeDefined();
		await expect(
			write!.execute("device-only-after-reapply", { path: kit.dir.join("internal-reapply.txt"), content: "x" }),
		).rejects.toThrow("Other filesystem paths are refused");
		expect(session.getActiveToolNames()).toEqual(expect.arrayContaining(["read", "write"]));
		expect(session.getActiveToolNames()).not.toContain("ambient_search");
		expect(deviceNames(session)).toContain("ambient_search");
	});

	it("upgrades explicit write selection while devices are already mounted", async () => {
		const session = await explicit(["read"], [customTool("mounted_runtime_search")]);
		expect(deviceNames(session)).toContain("mounted_runtime_search");

		await session.setActiveToolsByName(["read", "write"]);

		expect(deviceNames(session)).not.toContain("mounted_runtime_search");
		expect(specializedToolsPolicy(session)).toContain("`write`");
		const write = session.getToolByName("write");
		expect(write).toBeDefined();
		const target = kit.dir.join("mounted-runtime-upgrade.txt");
		await write!.execute("mounted-runtime-full-write", { path: target, content: "upgraded\n" });
		expect(await Bun.file(target).text()).toBe("upgraded\n");
	});

	it("mounts ambient MCP-shaped tools under xd:// when write was omitted", async () => {
		let mcpCalls = 0;
		const mcpTool = mcpShaped("mcp__test__search", {
			execute: async () => {
				mcpCalls++;
				return { content: [{ type: "text", text: "ok" }] };
			},
		});
		const session = await start({
			settings: Settings.isolated({ "generate_image.enabled": true }),
			toolNames: ["read", "generate_image"],
			customTools: [mcpTool],
		});
		expect(session.getActiveToolNames()).toEqual(expect.arrayContaining(["generate_image", "write"]));
		expect(session.getActiveToolNames()).not.toContain(mcpTool.name);
		expect(deviceNames(session)).toContain(mcpTool.name);
		expect(session.getAllToolNames()).toContain(mcpTool.name);
		const result = await session.getToolByName(mcpTool.name)!.execute("mcp-direct-dispatch", {});
		expect(result.content.find(part => part.type === "text")?.text).toBe("ok");
		expect(mcpCalls).toBe(1);
	});

	it("keeps the device-only write during enabled-set round trips", async () => {
		const session = await explicit(["read"], [mcpShaped("mcp__test__search")]);
		expect(session.getActiveToolNames()).toContain("write");

		await session.setActiveToolsByName(session.getEnabledToolNames());
		expect(session.getActiveToolNames()).not.toContain("mcp__test__search");
		expect(session.getActiveToolNames()).toContain("write");
		expect(deviceNames(session)).toContain("mcp__test__search");

		await session.refreshMCPTools([]);
		expect(session.getActiveToolNames()).toContain("write");
		expect(deviceNames(session)).toContain("mcp__test__search");
	});

	it.each([
		["xd:// devices", {}],
		["tool commands", COMMAND_MOUNT],
	])("preserves an explicitly requested write after MCP tools disconnect (%s)", async (_, settings) => {
		const session = await explicit(["read", "write"], [mcpShaped("mcp__test__search")], settings);
		await session.refreshMCPTools([]);
		expect(session.getActiveToolNames()).toContain("write");
	});

	it("unmounts devices when write is removed at runtime", async () => {
		const session = await explicit(["read", "write"], [customTool("ambient_search")]);
		expect(deviceNames(session)).toContain("ambient_search");

		await session.setActiveToolsByName(["read", "ambient_search"]);

		expect(session.getActiveToolNames()).toContain("ambient_search");
		expect(session.getActiveToolNames()).not.toContain("write");
		expect(session.getXdevToolEntries()).toEqual([]);
	});

	it("keeps ambient tools mounted after MCP disconnect with a device-only write", async () => {
		const session = await explicit(["read"], [customTool("ambient_search"), mcpShaped("mcp__test__search")]);

		await session.refreshMCPTools([]);

		expect(session.getActiveToolNames()).toContain("write");
		expect(session.getActiveToolNames()).not.toContain("ambient_search");
		expect(deviceNames(session)).toContain("ambient_search");
	});

	it("keeps ambient custom tools top-level when an explicit session omitted read", async () => {
		const session = await explicit(["bash"], [customTool("ambient_search")]);
		expect(session.getActiveToolNames()).not.toContain("read");
		expect(session.getActiveToolNames()).toContain("ambient_search");
		expect(deviceNames(session)).not.toContain("ambient_search");
	});

	it.each(["write", "read"])(
		"keeps ambient and RPC tools top-level when %s is shadowed by a custom tool",
		async shadowed => {
			const session = await explicit(["read"], [customTool("ambient_search"), customTool(shadowed)]);
			expect(session.hasBuiltInTool(shadowed)).toBe(false);
			await session.refreshRpcHostTools([rpcTool("rpc_shadow_search")]);
			expect(session.hasBuiltInTool(shadowed)).toBe(false);
			for (const name of ["ambient_search", "rpc_shadow_search"]) {
				expect(session.getActiveToolNames()).toContain(name);
				expect(deviceNames(session)).not.toContain(name);
				expect(commandNames(session)).not.toContain(name);
			}
		},
	);

	it("keeps newly discovered tools top-level after runtime read removal", async () => {
		const session = await explicit(["read", "bash"], []);
		await session.setActiveToolsByName(["bash"]);
		await session.refreshRpcHostTools([rpcTool("rpc_without_read")]);
		expect(session.getActiveToolNames()).not.toContain("read");
		expect(session.getActiveToolNames()).toContain("rpc_without_read");
		expect(deviceNames(session)).not.toContain("rpc_without_read");
	});

	it("mounts newly discovered RPC tools under xd:// when write was omitted", async () => {
		const session = await explicit(["read"], [], { "generate_image.enabled": false });
		// The device-only transport stays dormant until a mountable tool appears.
		expect(session.getXdevToolEntries()).toEqual([]);
		expect(session.getActiveToolNames()).not.toContain("write");
		await session.setActiveToolsByName(["read"]);
		expect(session.getActiveToolNames()).not.toContain("write");

		await session.refreshRpcHostTools([rpcTool("rpc_search")]);

		expect(session.getActiveToolNames()).toContain("write");
		expect(session.getActiveToolNames()).not.toContain("rpc_search");
		expect(deviceNames(session)).toContain("rpc_search");
		// The transport write rejects filesystem targets: the grant is xd:// only.
		const write = session.getToolByName("write");
		expect(write).toBeDefined();
		await expect(write!.execute("device-only-fs", { path: kit.dir.join("nope.txt"), content: "x" })).rejects.toThrow(
			"Other filesystem paths are refused",
		);
	});

	describe("with the opt-in tool-command mount", () => {
		it("mounts generate_image as a command in a default session", async () => {
			const session = await start({
				settings: Settings.isolated({ "generate_image.enabled": true, ...COMMAND_MOUNT }),
			});
			expect(session.getActiveToolNames()).not.toContain("generate_image");
			expect(commandNames(session)).toContain("generate_image");
			expect(deviceNames(session)).not.toContain("generate_image");
		});

		it("keeps ambient MCP-shaped and newly discovered RPC tools top-level when the explicit list omits bash", async () => {
			let mcpCalls = 0;
			const mcpTool = mcpShaped("mcp__test__search", {
				execute: async () => {
					mcpCalls++;
					return { content: [{ type: "text", text: "ok" }] };
				},
			});
			const session = await start({
				settings: Settings.isolated({ "generate_image.enabled": true, ...COMMAND_MOUNT }),
				toolNames: ["read", "generate_image"],
				customTools: [mcpTool],
			});
			expect(session.getActiveToolNames()).toEqual(expect.arrayContaining(["generate_image", mcpTool.name]));
			expect(session.getActiveToolNames()).not.toContain("write");
			expect(commandNames(session)).not.toContain(mcpTool.name);
			const result = await session.getToolByName(mcpTool.name)!.execute("mcp-direct-dispatch", {});
			expect(result.content.find(part => part.type === "text")?.text).toBe("ok");
			expect(mcpCalls).toBe(1);
			await session.refreshRpcHostTools([rpcTool("rpc_search")]);
			expect(session.getActiveToolNames()).toContain("rpc_search");
			expect(commandNames(session)).not.toContain("rpc_search");
		});

		it("mounts ambient custom tools when an explicit session includes bash", async () => {
			const session = await explicit(["bash"], [customTool("ambient_search")], COMMAND_MOUNT);
			expect(session.getActiveToolNames()).toContain("bash");
			expect(session.getActiveToolNames()).not.toContain("ambient_search");
			expect(commandNames(session)).toContain("ambient_search");
		});

		it("mounts newly discovered RPC tools while bash stays active", async () => {
			const session = await explicit(["read", "bash"], [], COMMAND_MOUNT);
			await session.setActiveToolsByName(["bash"]);
			await session.refreshRpcHostTools([rpcTool("rpc_without_read")]);
			expect(session.getActiveToolNames()).toEqual(["bash"]);
			expect(commandNames(session)).toContain("rpc_without_read");
		});
	});
});
