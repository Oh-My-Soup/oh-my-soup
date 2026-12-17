import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, mock, spyOn } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { AuthStorage } from "@oh-my-soup/pi-ai";
import { closeModelCache } from "@oh-my-soup/pi-catalog/model-cache";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { MCPManager } from "@oh-my-soup/pi-coding-agent/mcp/manager";
import type { MCPStdioServerConfig } from "@oh-my-soup/pi-coding-agent/mcp/types";
import { type CreateAgentSessionOptions, createAgentSession } from "@oh-my-soup/pi-coding-agent/sdk";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";

import { removeSyncWithRetries, Snowflake } from "@oh-my-soup/pi-utils";
import { getAgentDir, setAgentDir } from "@oh-my-soup/pi-utils/dirs";
import {
	BOUNDED_GUIDANCE_MODE,
	BOUNDED_GUIDANCE_TOOL_COUNT,
	CONTEXT_MODE_NO_INSTRUCTIONS_MODE,
	OVERSIZED_SCHEMA_MODE,
	SERVER_INSTRUCTIONS,
	TOOL_RESULT,
} from "./fixtures/instructions-mcp";
import { bareSessionOptions } from "./helpers/sdk-bare-session";

// Contract: a deferred interactive (`hasUI`) session runs MCP discovery off the
// first-paint path; the later `refreshMCPTools` rebuild adds one bounded route
// section for every mounted MCP tool plus any server instructions. Tools mount as
// `xd://` devices by default; the opt-in command mount lists them as bash commands.
const FIXTURE_PATH = path.join(import.meta.dir, "fixtures", "instructions-mcp.ts");
const MCP_TOOL_NAME = "mcp__instr_do_thing";
/** Route line for the fixture's backtick-named tool: escaped label, normalized mount path. */
const DO_THING_ROUTE = '- "do\\u0060thing" → `xd://mcp__instr_do_thing`';
const MCP_ROUTE_SECTION = "## MCP Tool Routes";
const INSTRUCTIONS_SECTION = "## MCP Server Instructions";
const CONTEXT_MODE_ROUTE = '- "ctx_execute" → `xd://mcp__context_mode_ctx_execute`';
const CONTEXT_MODE_MCP_TOOL_NAME = "mcp__context_mode_ctx_execute";
const USER_APPEND_MARKER = "USER_APPEND_SENTINEL_7d13f2: prefer Bun APIs over Node APIs.";
/** The route section's instruction to read an `xd://` path before first use. */
const READ_FIRST_CLAUSE = "for docs + JSON schema before first use";
/** Command-mount counterparts: the opt-in mount runs tools as bash commands while `xd://` is off. */
const COMMAND_MOUNT = { "tools.commands": true, "tools.xdev": false } as const;
const DO_THING_COMMAND = '- `mcp__instr_do_thing` (MCP tool "do\\u0060thing")';
const MCP_COMMAND_SECTION = "## MCP Tool Commands";

/** The rendered `## MCP Tool Routes` section, up to the next heading. */
function routeSection(prompt: string): string {
	const start = prompt.indexOf(MCP_ROUTE_SECTION);
	if (start === -1) return "";
	const end = prompt.indexOf("\n#", start + MCP_ROUTE_SECTION.length);
	return prompt.slice(start, end === -1 ? undefined : end);
}

/**
 * Polls `read` until `done` accepts its value or 12s elapse. Deferred discovery is
 * a real child-process handshake with no completion signal, so fake timers cannot drive it.
 */
async function eventually<T>(read: () => T, done: (value: T) => boolean): Promise<T> {
	const deadline = Date.now() + 12_000;
	let value = read();
	while (!done(value) && Date.now() < deadline) {
		await Bun.sleep(10);
		value = read();
	}
	return value;
}

const server = (...args: string[]): MCPStdioServerConfig => ({
	type: "stdio",
	command: process.execPath,
	args: [FIXTURE_PATH, ...args],
});
const promptOf = (session: AgentSession) => session.systemPrompt.join("\n");
const textOf = (result: { content: { type: string; text?: string }[] } | undefined) =>
	result?.content.find(part => part.type === "text")?.text;

describe("createAgentSession MCP server instructions (deferred UI)", () => {
	let tempDir: string;
	let authStorage: AuthStorage;
	let modelRegistry: ModelRegistry;
	// Discovery resolves user-level MCP config through the process-global agent
	// directory; redirect it and os.homedir() so only the fixture server spawns.
	let originalAgentDir: string;
	let isolatedHome: string;

	beforeAll(async () => {
		isolatedHome = path.join(os.tmpdir(), `pi-sdk-mcp-instr-home-${Snowflake.next()}`);
		const isolatedAgentDir = path.join(isolatedHome, ".oms", "agent");
		fs.mkdirSync(isolatedAgentDir, { recursive: true });
		originalAgentDir = getAgentDir();
		setAgentDir(isolatedAgentDir);
		authStorage = await AuthStorage.create(":memory:");
		modelRegistry = new ModelRegistry(authStorage);
	});

	afterAll(() => {
		authStorage.close();
		// Release `<isolatedAgentDir>/models.db` so Windows can delete the isolated home.
		closeModelCache();
		setAgentDir(originalAgentDir);
		removeSyncWithRetries(isolatedHome);
	});

	beforeEach(() => {
		tempDir = path.join(os.tmpdir(), `pi-sdk-mcp-instr-${Snowflake.next()}`);
		fs.mkdirSync(tempDir, { recursive: true });
		spyOn(os, "homedir").mockReturnValue(isolatedHome);
		writeServers({ instr: server() });
	});

	afterEach(() => {
		removeSyncWithRetries(tempDir);
		mock.restore();
	});

	function writeServers(servers: Record<string, MCPStdioServerConfig & { instructions?: boolean }>) {
		fs.writeFileSync(path.join(tempDir, ".mcp.json"), JSON.stringify({ mcpServers: servers }));
	}

	/**
	 * `settings` defaults to a zero startup window, which (without `hasUI`) waits for the
	 * fixture to connect during creation, so the first prompt already carries its state.
	 */
	async function withSession(
		options: Partial<CreateAgentSessionOptions>,
		run: (session: AgentSession) => Promise<void>,
	): Promise<void> {
		const { session } = await createAgentSession({
			...bareSessionOptions(),
			cwd: tempDir,
			agentDir: tempDir,
			modelRegistry,
			sessionManager: SessionManager.inMemory(),
			settings: Settings.isolated(options.hasUI ? {} : { "mcp.startupTimeoutMs": 0 }),
			model: getBundledModel("openai", "gpt-4o-mini"),
			enableMCP: true,
			...options,
		});
		try {
			await run(session);
		} finally {
			await session.dispose();
		}
	}

	it("omits an opted-out server's instructions and the empty heading, and keeps its tools", async () => {
		writeServers({ instr: { ...server(), instructions: false } });
		await withSession({}, async session => {
			expect(promptOf(session)).not.toContain(SERVER_INSTRUCTIONS);
			expect(promptOf(session)).not.toContain(INSTRUCTIONS_SECTION);
			expect(textOf(await session.getToolByName(MCP_TOOL_NAME)?.execute("opted-out", {}))).toBe(TOOL_RESULT);
		});
	}, 20_000);

	it("keeps other servers' instructions when one server opts out", async () => {
		writeServers({ instr: { ...server(), instructions: false }, other: server("--other") });
		await withSession({}, async session => {
			const prompt = promptOf(session);
			expect(prompt).toContain(`### other\n${SERVER_INSTRUCTIONS}`);
			expect(prompt).not.toContain("### instr");
			expect(prompt.split(SERVER_INSTRUCTIONS)).toHaveLength(2);
		});
	}, 20_000);

	it("folds server instructions and routes into the prompt once deferred discovery connects", async () => {
		await withSession({ hasUI: true }, async session => {
			expect(promptOf(session)).not.toContain(SERVER_INSTRUCTIONS);
			const prompt = await eventually(
				() => promptOf(session),
				text => text.includes(SERVER_INSTRUCTIONS) && text.includes(DO_THING_ROUTE),
			);
			// The instructions are framed under the MCP section, and guidance keeps the escaped original
			// tool name while routing through the exact normalized name mounted in the live xd:// registry.
			expect(prompt).toContain(INSTRUCTIONS_SECTION);
			expect(prompt).toContain(SERVER_INSTRUCTIONS);
			expect(prompt).toContain(DO_THING_ROUTE);
		});
	}, 20_000);

	it("keeps the user append prompt out of the MCP instructions section", async () => {
		await withSession({ appendSystemPrompt: USER_APPEND_MARKER }, async session => {
			const prompt = promptOf(session);
			const boundary = prompt.indexOf("\n## User Instructions\n\n");
			expect(boundary).toBeGreaterThan(prompt.indexOf(SERVER_INSTRUCTIONS));
			expect(prompt.slice(prompt.indexOf(INSTRUCTIONS_SECTION), boundary)).not.toContain(USER_APPEND_MARKER);
			expect(prompt.slice(boundary)).toContain(USER_APPEND_MARKER);
		});
	}, 20_000);

	it("renders a mounted Context Mode route when initialize omits instructions", async () => {
		writeServers({ "context-mode": server(CONTEXT_MODE_NO_INSTRUCTIONS_MODE) });
		await withSession({ hasUI: true }, async session => {
			expect(promptOf(session)).not.toContain(CONTEXT_MODE_ROUTE);
			const prompt = await eventually(
				() => promptOf(session),
				text => text.includes(CONTEXT_MODE_ROUTE),
			);
			expect(prompt).toContain(CONTEXT_MODE_ROUTE);
			expect(session.getXdevToolEntries().map(entry => entry.name)).toContain(CONTEXT_MODE_MCP_TOOL_NAME);
			expect(session.getActiveToolNames()).not.toContain(CONTEXT_MODE_MCP_TOOL_NAME);
			expect(prompt.split(MCP_ROUTE_SECTION)).toHaveLength(2);
			expect(prompt).not.toContain(INSTRUCTIONS_SECTION);
		});
	}, 20_000);

	it("bounds mounted route guidance deterministically and points to the live xd:// inventory", async () => {
		writeServers({ instr: server(BOUNDED_GUIDANCE_MODE) });
		await withSession({ hasUI: true }, async session => {
			const prompt = await eventually(
				() => promptOf(session),
				text => text.includes(SERVER_INSTRUCTIONS) && text.includes(MCP_ROUTE_SECTION),
			);
			const lines = prompt.split("\n");
			const renderedMappings = lines.filter(line => line.startsWith('- "row_'));
			expect(renderedMappings).toHaveLength(64);
			expect(renderedMappings[0]).toBe('- "row_aa" → `xd://mcp__instr_row_aa` — Bounded guidance fixture tool aa.');
			expect(renderedMappings[63]).toBe('- "row_cl" → `xd://mcp__instr_row_cl` — Bounded guidance fixture tool cl.');
			expect(prompt).not.toContain('- "row_cm" → `xd://mcp__instr_row_cm`');
			// Truncation notice present (row_cm absent above proves the cap applied).
			expect(prompt).toContain("omitted");
			// Every mounted MCP tool is listed exactly once: routed tools on their route line with the
			// catalog summary, and the tool the bound omits on its catalog line.
			expect(prompt).toContain("- mcp__instr_row_cm — Bounded guidance fixture tool cm.");
			const mountedRows = session
				.getXdevToolEntries()
				.map(entry => entry.name)
				.filter(name => name.startsWith("mcp__instr_row_"));
			expect(mountedRows).toHaveLength(BOUNDED_GUIDANCE_TOOL_COUNT);
			const listings = (name: string) =>
				lines.filter(line => line.includes(`\`xd://${name}\``) || line.startsWith(`- ${name} — `)).length;
			expect(mountedRows.filter(name => listings(name) !== 1)).toEqual([]);
		});
	}, 20_000);

	it.each([
		{
			name: "inlined docs keep only the name mapping and ask for no discovery read",
			mode: [],
			heading: true,
			route: DO_THING_ROUTE,
		},
		{
			name: "docs overflowing the cap fall back to one route line with the summary and a read-first ask",
			mode: [OVERSIZED_SCHEMA_MODE],
			heading: false,
			route: `${DO_THING_ROUTE} — Fixture tool returning a deterministic sentinel.`,
		},
	])(
		"inline device docs: $name",
		async ({ mode, heading, route }) => {
			writeServers({ instr: server(...mode) });
			const settings = Settings.isolated({ "tools.xdevDocs": "inline", "mcp.startupTimeoutMs": 0 });
			await withSession({ settings }, async session => {
				const prompt = promptOf(session);
				expect(prompt.includes("## mcp__instr_do_thing")).toBe(heading);
				expect(prompt.split("\n")).toContain(route);
				expect(routeSection(prompt).includes(READ_FIRST_CLAUSE)).toBe(!heading);
				if (!heading) expect(prompt.split(`xd://${MCP_TOOL_NAME}`)).toHaveLength(2);
			});
		},
		20_000,
	);

	it("mounts deferred MCP tools when CLI filtering grants read but omits write", async () => {
		await withSession({ hasUI: true, toolNames: ["read"] }, async session => {
			expect(session.getActiveToolNames()).toContain("read");
			// A device-only write supplies the xd:// execution half without granting filesystem mutation,
			// so deferred MCP tools mount after connection instead of shipping their full schemas top-level.
			// Mount state lands before the awaited system-prompt rebuild while agent tools land after it,
			// so poll for the whole applied selection (mounted MCP tool AND transport write).
			const { mountedNames, activeNames } = await eventually(
				() => ({
					mountedNames: session.getXdevToolEntries().map(entry => entry.name),
					activeNames: session.getActiveToolNames(),
				}),
				state => state.mountedNames.includes(MCP_TOOL_NAME) && state.activeNames.includes("write"),
			);
			expect(activeNames).toContain("read");
			expect(activeNames).toContain("write");
			expect(activeNames).not.toContain(MCP_TOOL_NAME);
			expect(mountedNames).toContain(MCP_TOOL_NAME);
			expect(textOf(await session.getToolByName(MCP_TOOL_NAME)?.execute("deferred", {}))).toBe(TOOL_RESULT);
		});
	}, 20_000);

	it("keeps an explicitly requested deferred MCP tool top-level after connection", async () => {
		await withSession({ hasUI: true, toolNames: ["read", MCP_TOOL_NAME] }, async session => {
			const activeNames = await eventually(
				() => session.getActiveToolNames(),
				names => names.includes(MCP_TOOL_NAME),
			);
			const prompt = await eventually(
				() => promptOf(session),
				text => text.includes(SERVER_INSTRUCTIONS),
			);
			expect(activeNames).toContain(MCP_TOOL_NAME);
			expect(session.getXdevToolEntries().map(entry => entry.name)).not.toContain(MCP_TOOL_NAME);
			expect(prompt).toContain(INSTRUCTIONS_SECTION);
			expect(prompt).toContain(SERVER_INSTRUCTIONS);
			expect(prompt).not.toContain(`xd://${MCP_TOOL_NAME}`);
		});
	}, 20_000);

	it("keeps deferred tools top-level when an explicit session omitted read", async () => {
		await withSession({ hasUI: true, toolNames: ["bash"] }, async session => {
			const activeNames = await eventually(
				() => session.getActiveToolNames(),
				names => names.includes(MCP_TOOL_NAME),
			);
			expect(activeNames).not.toContain("read");
			expect(activeNames).toContain(MCP_TOOL_NAME);
			expect(session.getXdevToolEntries().map(entry => entry.name)).not.toContain(MCP_TOOL_NAME);
		});
	}, 20_000);

	describe("with the opt-in tool-command mount", () => {
		const commandSettings = (extra: Record<string, unknown> = {}) =>
			Settings.isolated({ ...COMMAND_MOUNT, ...extra });

		it("lists mounted MCP tools as commands once deferred discovery connects", async () => {
			await withSession({ hasUI: true, settings: commandSettings() }, async session => {
				const prompt = await eventually(
					() => promptOf(session),
					text => text.includes(SERVER_INSTRUCTIONS) && text.includes(DO_THING_COMMAND),
				);
				expect(prompt).toContain(DO_THING_COMMAND);
				expect(prompt.split(MCP_COMMAND_SECTION)).toHaveLength(2);
				expect(prompt).not.toContain(MCP_ROUTE_SECTION);
				expect(session.getToolCommandEntries().map(entry => entry.name)).toContain(MCP_TOOL_NAME);
				expect(session.getXdevToolEntries()).toEqual([]);
			});
		}, 20_000);

		it("bounds mounted command guidance deterministically and lists the live command inventory", async () => {
			writeServers({ instr: server(BOUNDED_GUIDANCE_MODE) });
			await withSession({ hasUI: true, settings: commandSettings() }, async session => {
				const prompt = await eventually(
					() => promptOf(session),
					text => text.includes(SERVER_INSTRUCTIONS) && text.includes(MCP_COMMAND_SECTION),
				);
				const lines = prompt.split("\n");
				const renderedMappings = lines.filter(line => line.includes('(MCP tool "row_'));
				expect(renderedMappings).toHaveLength(64);
				expect(renderedMappings[0]).toBe(
					'- `mcp__instr_row_aa` (MCP tool "row_aa") — Bounded guidance fixture tool aa.',
				);
				expect(renderedMappings[63]).toBe(
					'- `mcp__instr_row_cl` (MCP tool "row_cl") — Bounded guidance fixture tool cl.',
				);
				expect(prompt).toContain("omitted");
				// The tool the bound omits still appears once, on its catalog line.
				const omittedLine = lines.find(
					line => line.includes("mcp__instr_row_cm") && line.includes("Bounded guidance fixture tool cm."),
				);
				expect(omittedLine).not.toContain("(MCP tool");
				const mountedRows = session
					.getToolCommandEntries()
					.map(entry => entry.name)
					.filter(name => name.startsWith("mcp__instr_row_"));
				expect(mountedRows).toHaveLength(BOUNDED_GUIDANCE_TOOL_COUNT);
				const listings = (name: string) => lines.filter(line => line.includes(`\`${name}\``)).length;
				expect(mountedRows.filter(name => listings(name) !== 1)).toEqual([]);
			});
		}, 20_000);

		it.each([
			{ name: "inlined docs keep only the name mapping", mode: [], heading: true, route: DO_THING_COMMAND },
			{
				name: "docs overflowing the cap fall back to one route line with the summary",
				mode: [OVERSIZED_SCHEMA_MODE],
				heading: false,
				route: `${DO_THING_COMMAND} — Fixture tool returning a deterministic sentinel.`,
			},
		])(
			"inline command docs: $name",
			async ({ mode, heading, route }) => {
				writeServers({ instr: server(...mode) });
				const settings = commandSettings({ "tools.commandDocs": "inline", "mcp.startupTimeoutMs": 0 });
				await withSession({ settings }, async session => {
					const prompt = promptOf(session);
					expect(prompt.includes("## mcp__instr_do_thing")).toBe(heading);
					expect(prompt.split("\n")).toContain(route);
					if (!heading) expect(prompt.split("\n").filter(line => line.includes(MCP_TOOL_NAME))).toEqual([route]);
				});
			},
			20_000,
		);

		it("keeps deferred MCP tools top-level when the CLI list omits bash", async () => {
			await withSession({ hasUI: true, toolNames: ["read"], settings: commandSettings() }, async session => {
				const activeNames = await eventually(
					() => session.getActiveToolNames(),
					names => names.includes(MCP_TOOL_NAME),
				);
				expect(activeNames).toContain("read");
				expect(activeNames).not.toContain("write");
				expect(activeNames).toContain(MCP_TOOL_NAME);
				expect(session.getToolCommandEntries()).toEqual([]);
				expect(textOf(await session.getToolByName(MCP_TOOL_NAME)?.execute("deferred", {}))).toBe(TOOL_RESULT);
			});
		}, 20_000);

		it("mounts deferred tools when an explicit session includes bash", async () => {
			await withSession({ hasUI: true, toolNames: ["bash"], settings: commandSettings() }, async session => {
				const mountedNames = await eventually(
					() => session.getToolCommandEntries().map(entry => entry.name),
					names => names.includes(MCP_TOOL_NAME),
				);
				expect(session.getActiveToolNames()).not.toContain("read");
				expect(session.getActiveToolNames()).not.toContain(MCP_TOOL_NAME);
				expect(mountedNames).toContain(MCP_TOOL_NAME);
			});
		}, 20_000);
	});

	// Regression for #15705: connection order varies; the section must not follow
	// it, or every reorder rewrites the provider prompt cache.
	it("renders server instructions in name order regardless of connection order", async () => {
		const renderSection = async (connectOrder: string[]): Promise<string> => {
			const manager = new MCPManager(tempDir, async () => ({ configs: {}, sources: {}, exaApiKeys: [] }));
			let section = "";
			try {
				for (const name of connectOrder) await manager.connectServers({ [name]: server() }, {}, undefined, 0);
				await withSession({ settings: Settings.isolated({}), mcpManager: manager }, async session => {
					section = promptOf(session).slice(promptOf(session).indexOf(INSTRUCTIONS_SECTION));
				});
			} finally {
				await manager.disconnectAll();
			}
			return section;
		};

		const lateAlpha = await renderSection(["zeta", "alpha"]);
		expect(lateAlpha.indexOf("### alpha\n")).toBeGreaterThan(-1);
		expect(lateAlpha.indexOf("### alpha\n")).toBeLessThan(lateAlpha.indexOf("### zeta\n"));
		expect(await renderSection(["alpha", "zeta"])).toBe(lateAlpha);
	}, 30_000);

	// Regression for #16882: ACP sessions run with `enableMCP: false` and keep client
	// servers in a host-owned manager whose instructions reach the prompt via the host source.
	it("renders instructions from a host-owned manager when the session has no MCP of its own", async () => {
		const manager = new MCPManager(tempDir, async () => ({ configs: {}, sources: {}, exaApiKeys: [] }));
		try {
			await withSession({ settings: Settings.isolated({}), enableMCP: false }, async session => {
				session.setMcpServerInstructionsSource(() => manager.getServerInstructions());
				await manager.connectServers({ demo: server() }, {}, undefined, 0);
				await session.refreshMCPTools(manager.getTools());
				expect(promptOf(session)).toContain(INSTRUCTIONS_SECTION);
				expect(promptOf(session)).toContain(`### demo\n${SERVER_INSTRUCTIONS}`);

				await manager.disconnectAll();
				await session.refreshMCPTools([]);
				expect(promptOf(session)).not.toContain(SERVER_INSTRUCTIONS);
			});
		} finally {
			await manager.disconnectAll();
		}
	}, 20_000);
});
