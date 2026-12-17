import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { Agent } from "@oh-my-soup/pi-agent-core";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { TempDir } from "@oh-my-soup/pi-utils";
import { ModelRegistry } from "../src/config/model-registry";
import { Settings } from "../src/config/settings";
import { loadMnemopiConfig } from "../src/mnemopi/config";
import { evidenceDigest } from "../src/mnemopi/evidence";
import { loadMnemopi, loadMnemopiCore } from "../src/mnemopi/module";
import { MnemopiSessionState } from "../src/mnemopi/state";
import { AgentSession } from "../src/session/agent-session";
import { SessionManager } from "../src/session/session-manager";
import type { ToolSession } from "../src/tools";
import { MemoryRetainTool } from "../src/tools/memory-retain";
import { ReadTool } from "../src/tools/read";
import { cfgToolsRestrictedFolders } from "../src/tools/settings";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";

const belief = { subject: "project", predicate: "test command", value: "bun test" };
const item = { content: "The project test command is bun test.", belief };

function toolSession(settings: Settings, cwd: string): ToolSession {
	return { settings, cwd, hasUI: false, getSessionFile: () => null, getSessionSpawns: () => null };
}

async function openMemory(root: TempDir, overrides: Record<string, unknown> = {}) {
	await Promise.all([loadMnemopi(), loadMnemopiCore()]);
	const settings = Settings.isolated({
		"memory.backend": "mnemopi",
		"mnemopi.dbPath": root.join("memory.db"),
		"mnemopi.scoping": "global",
		"mnemopi.noEmbeddings": true,
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.proactiveLinking": false,
		...overrides,
	});
	const tools = toolSession(settings, root.path());
	const model = getBundledModel("anthropic", "claude-sonnet-4-5");
	if (!model) throw new Error("Missing bundled test model");
	const auth = createInMemoryAuthStorage();
	const session = new AgentSession({
		agent: new Agent({ initialState: { model, tools: [new ReadTool(tools)] } }),
		sessionManager: SessionManager.inMemory(root.path()),
		modelRegistry: new ModelRegistry(auth),
		settings,
	});
	const state = new MnemopiSessionState({
		session,
		sessionId: session.sessionId,
		config: loadMnemopiConfig(settings, root.path()),
	});
	tools.getMnemopiSessionState = () => state;
	tools.getClientBridge = () => session.clientBridge;
	tools.getEnabledToolNames = () => session.getEnabledToolNames();
	return {
		tool: new MemoryRetainTool(tools),
		state,
		session,
		async [Symbol.asyncDispose]() {
			await state.dispose();
			await session.dispose();
			auth.close();
		},
	};
}

describe("structured retain", () => {
	it("does not advertise or accept claims on Hindsight or explicitly disabled Mnemopi", async () => {
		for (const backend of ["hindsight", "mnemopi"]) {
			const settings = Settings.isolated({
				"memory.backend": backend,
				"mnemopi.contradictionMode": backend === "mnemopi" ? "off" : "active",
			});
			const tool = new MemoryRetainTool(toolSession(settings, process.cwd()));
			expect(JSON.stringify(tool.parameters.toJsonSchema())).not.toContain('"belief"');
			expect(tool.description).not.toContain("cardinality");
			await expect(tool.execute("disabled", { items: [item] })).rejects.toThrow(/contradiction mode/);
		}
	});

	it("offers claims before startup in shadow mode without granting a per-project bank global scope", () => {
		const settings = Settings.isolated({
			"memory.backend": "mnemopi",
			"mnemopi.scoping": "per-project",
			"mnemopi.contradictionMode": "shadow",
		});
		const tool = new MemoryRetainTool(toolSession(settings, process.cwd()));
		const schema = tool.parameters;
		expect(tool.description).toContain("cardinality");
		for (const cardinality of ["state", "single", "many"]) {
			expect(schema.allows({ items: [{ ...item, belief: { ...belief, cardinality } }] })).toBe(true);
		}
		expect(schema.allows({ items: [item] })).toBe(true);
		expect(schema.allows({ items: [{ ...item, scope: "global" }] })).toBe(false);
		for (const invalid of [
			{ subject: " " },
			{ predicate: null },
			{ value: 3 },
			{ cardinality: "unique" },
			{ condition: "" },
			{ sessionOnly: "true" },
			{ correction: 1 },
			{ authority: "user" },
			{ evidence: { path: "file", digest: "forged" } },
		]) {
			expect(schema.allows({ items: [{ ...item, belief: { ...belief, ...invalid } }] })).toBe(false);
		}
	});

	it("accepts an explicit correction without cardinality but leaves coexisting values independent", async () => {
		await using root = await TempDir.create("@retain-correction-");
		await using memory = await openMemory(root);
		const { tool, state } = memory;
		const channel = { subject: "planetarium", predicate: "uplink channel" };
		const component = { subject: "planetarium", predicate: "lens coating", cardinality: "many" } as const;
		await tool.execute("prior", {
			items: [
				{ content: "Planetarium uplink is amber.", belief: { ...channel, value: "amber" } },
				{ content: "Planetarium lens has fluorite.", belief: { ...component, value: "fluorite" } },
			],
		});
		await tool.execute("correction", {
			items: [
				{
					content: "Correction: planetarium uplink switched to teal.",
					belief: { ...channel, value: "teal", correction: true },
				},
				{ content: "Planetarium lens also has silica.", belief: { ...component, value: "silica" } },
			],
		});
		expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({ active: 3, superseded: 1, contradictions: 1 });
		const results = await state.collectScopedRecallResults("planetarium");
		const texts = results.map(row => row.content).join("\n");
		expect(texts).not.toContain("amber");
		expect(texts).toContain("teal");
		expect(texts).toContain("fluorite");
		expect(texts).toContain("silica");
	});

	it("binds a correction to file bytes without copying them, then withdraws it when read permission changes", async () => {
		await using root = await TempDir.create("@retain-evidence-");
		await using memory = await openMemory(root);
		const { tool, state, session } = memory;
		const text = "# local verification instructions\r\nbun test\r\n";
		await Bun.write(root.join("docs/checks.md"), text);
		const context = "npm test failed: missing script. bun test passed.";
		const params = {
			items: [
				{
					content: "Run quartzsuite with bun test.",
					context,
					belief: {
						...belief,
						value: " bun test ",
						cardinality: "state" as const,
						condition: " CI ",
						correction: true,
						sessionOnly: true,
						evidencePath: "docs\\checks.md",
					},
				},
			],
		};
		await tool.execute("project", params);
		const row = state.memory.beam.db
			.query<{ id: string; metadata_json: string; veracity: string }, []>(
				"SELECT id, metadata_json, veracity FROM working_memory",
			)
			.get()!;
		expect(row.veracity).toBe("tool");
		expect(JSON.parse(row.metadata_json)).toEqual({
			tool: "retain",
			session_id: session.sessionId,
			cwd: root.path(),
			rewardProject: true,
			context,
			belief: {
				...belief,
				cardinality: "state",
				condition: "CI",
				correction: true,
				sessionOnly: true,
				evidence: { path: "docs/checks.md", digest: new Bun.CryptoHasher("sha256").update(text).digest("hex") },
			},
		});
		const recalled = async () =>
			(await state.collectScopedRecallResults("quartzsuite")).some(hit => hit.id === row.id);
		expect(await recalled()).toBe(true);
		cfgToolsRestrictedFolders.set(session.settings, ["docs"]);
		expect(await recalled()).toBe(false);
		await expect(tool.execute("restricted", params)).rejects.toThrow(/evidencePath/);
		cfgToolsRestrictedFolders.set(session.settings, []);
		expect(await recalled()).toBe(true);
		session.setClientBridge({ capabilities: { readTextFile: true } });
		expect(await recalled()).toBe(false);
		await expect(tool.execute("editor", params)).rejects.toThrow(/evidencePath/);
		expect(state.memory.get(row.id)).toMatchObject({ content: params.items[0]!.content });
	});

	it("requires write approval for global claims and rejects a global file dependency before writing the batch", async () => {
		await using root = await TempDir.create("@retain-global-");
		await using memory = await openMemory(root, { "mnemopi.contradictionMode": "shadow" });
		const { tool, state } = memory;
		const globalItem = { ...item, scope: "global" } as const;
		expect(tool.approval({ items: [item, globalItem] })).toBe("write");
		await expect(
			tool.execute("global-file", {
				items: [item, { ...globalItem, belief: { ...belief, evidencePath: "package.json" } }],
			}),
		).rejects.toThrow(/global belief/);
		const forged = { ...item, belief: { ...belief, authority: "user" } };
		await expect(tool.execute("forged", { items: [forged] })).rejects.toThrow(/belief fields/);
		await tool.execute("global", { items: [globalItem] });
		expect(
			state.memory.beam.db
				.query("SELECT json_extract(metadata_json, '$.beliefGlobal') AS shared FROM working_memory")
				.all(),
		).toEqual([{ shared: 1 }]);
	});
});

describe("workspace evidence", () => {
	it("rehashes same-size edits, rejects missing files and reapplies read policy to a previously valid path", async () => {
		await using root = await TempDir.create("@evidence-recheck-");
		const file = root.join("version.txt");
		await Bun.write(file, "one");
		const before = await evidenceDigest(root.path(), "version.txt");
		await Bun.write(file, "two");
		expect(await evidenceDigest(root.path(), "version.txt")).toBe(
			new Bun.CryptoHasher("sha256").update("two").digest("hex"),
		);
		expect(before).toBe(new Bun.CryptoHasher("sha256").update("one").digest("hex"));
		for (const policy of ["deny", "prompt"]) {
			const settings = Settings.isolated({ "tools.approval": { read: policy } });
			expect(await evidenceDigest(root.path(), "version.txt", { settings })).toBeUndefined();
		}
		await fs.unlink(file);
		expect(await evidenceDigest(root.path(), "version.txt")).toBeUndefined();
	});

	it("rejects untrusted path escapes, links, sensitive files, binary data and oversize files", async () => {
		await using root = await TempDir.create("@evidence-unsafe-");
		const workspace = root.join("workspace");
		await Bun.write(root.join("outside/config.txt"), "not in project");
		await Bun.write(root.join("workspace/src/config.txt"), "in project");
		await fs.symlink(root.join("workspace/src"), root.join("workspace/link"), "junction");
		await fs.link(root.join("outside/config.txt"), root.join("workspace/hard.txt"));
		await Bun.write(root.join("workspace/.env"), "KEY=value");
		await Bun.write(root.join("workspace/credentials.yaml"), "api: value");
		await Bun.write(root.join("workspace/notes.txt"), "ghp_1234567890123456789012345678");
		await Bun.write(root.join("workspace/invalid.txt"), new Uint8Array([0xff]));
		await Bun.write(root.join("workspace/zero.txt"), "a\0b");
		await Bun.write(root.join("workspace/large.txt"), "x".repeat(1024 * 1024 + 1));
		for (const file of [
			root.join("outside/config.txt"),
			"../outside/config.txt",
			"src/../src/config.txt",
			"src",
			"link/config.txt",
			"hard.txt",
			".env",
			"credentials.yaml",
			"notes.txt",
			"invalid.txt",
			"zero.txt",
			"large.txt",
		]) {
			expect(await evidenceDigest(workspace, file)).toBeUndefined();
		}
	});
});
