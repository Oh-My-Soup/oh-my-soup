import { afterEach, beforeEach, describe, expect, it, vi } from "bun:test";
import { Agent } from "@oh-my-soup/pi-agent-core";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { EditTool } from "@oh-my-soup/pi-coding-agent/edit";
import { LspTool } from "@oh-my-soup/pi-coding-agent/lsp";
import { BiomeClient } from "@oh-my-soup/pi-coding-agent/lsp/clients";
import * as lspConfigs from "@oh-my-soup/pi-coding-agent/lsp/config";
import type { ServerConfig } from "@oh-my-soup/pi-coding-agent/lsp/types";
import { mnemopiBackend } from "@oh-my-soup/pi-coding-agent/mnemopi/backend";
import * as feedback from "@oh-my-soup/pi-coding-agent/mnemopi/reward-check";
import type { RewardSession } from "@oh-my-soup/pi-coding-agent/mnemopi/reward-session";
import { getMnemopiSessionState } from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import type { AuthStorage } from "@oh-my-soup/pi-coding-agent/session/auth-storage";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import { ToolChoiceQueue } from "@oh-my-soup/pi-coding-agent/session/tool-choice-queue";
import type { DeferredDiagnosticsEntry, ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { AstEditTool } from "@oh-my-soup/pi-coding-agent/tools/ast-edit";
import { WriteTool } from "@oh-my-soup/pi-coding-agent/tools/write";
import { ensureTheme } from "@oh-my-soup/pi-coding-agent/ui/theme/service";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "../helpers/agent-session-setup";
import { writeFakeExecutable } from "../helpers/fake-executable";
import { restoreEnvValue } from "../helpers/settings-test-state";

let root: TempDir;
let auth: AuthStorage;
let agent: AgentSession;
let tools: ToolSession;
let rewards: RewardSession;
/** The LSP config every lookup in the session sees; no user or project config is read. */
let lspConfig: lspConfigs.LspConfig;

function useLspConfig(config: lspConfigs.LspConfig): void {
	lspConfig = config;
}

beforeEach(async () => {
	ensureTheme();
	root = TempDir.createSync("@oms-diagnostic-rewards-");
	auth = createInMemoryAuthStorage();
	const settings = Settings.isolated({
		"memory.backend": "mnemopi",
		"mnemopi.scoping": "global",
		"mnemopi.dbPath": root.join("bank.db"),
		"mnemopi.noEmbeddings": true,
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.contradictionMode": "off",
		"lsp.diagnosticsOnWrite": true,
		"lsp.diagnosticsOnEdit": true,
		"lsp.diagnosticsDeduplicate": true,
		"lsp.formatOnWrite": false,
	});
	agent = new AgentSession({
		agent: new Agent({ initialState: { systemPrompt: [], tools: [], messages: [] } }),
		sessionManager: SessionManager.inMemory(root.path()),
		modelRegistry: new ModelRegistry(auth, undefined, { ignoreLocalModelConfig: true }),
		settings,
	});
	await mnemopiBackend.start({
		session: agent,
		settings,
		modelRegistry: agent.modelRegistry,
		agentDir: root.path(),
		taskDepth: 0,
	});
	const state = getMnemopiSessionState(agent);
	if (!state?.rewards) throw new Error("Expected the isolated session to have a reward ledger");
	rewards = state.rewards;
	const versions = new Map<string, number>();
	tools = {
		settings,
		cwd: root.path(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		getSessionId: () => agent.sessionId,
		getMnemopiSessionState: () => state,
		recordFileChange: change => rewards.recordChange(change),
		bumpFileMutationVersion(file) {
			const version = (versions.get(file) ?? 0) + 1;
			versions.set(file, version);
			return version;
		},
		getFileMutationVersion: file => versions.get(file) ?? 0,
	};
	useLspConfig({ servers: {} });
	vi.spyOn(lspConfigs, "getConfig").mockImplementation(() => lspConfig);
});

afterEach(async () => {
	vi.restoreAllMocks();
	await agent.dispose();
	auth.close();
	await root.remove();
});

/** Check the committed file, not the text submitted to the tool. */
function equalityRule(release?: Promise<void>): ServerConfig {
	return {
		command: "strict-equality",
		fileTypes: ["ts"],
		rootMarkers: [],
		createClient: () => ({
			format: async (_file, text) => text.trimEnd() + "\n",
			async lint(file) {
				const source = await Bun.file(file).text();
				const character = source.indexOf(" == ");
				await release;
				if (character < 0) return [];
				return [
					{
						severity: 1,
						message: "Use strict equality",
						range: { start: { line: 0, character }, end: { line: 0, character: character + 4 } },
					},
				];
			},
		}),
	};
}

/** Observe the real settlement event, since disk revalidation runs off the editor path. */
function watchOutcomes() {
	let next = Promise.withResolvers<void>();
	const begin = rewards.beginObservation.bind(rewards);
	vi.spyOn(rewards, "beginObservation").mockImplementation((...args) => {
		const finish = begin(...args);
		if (!finish) return;
		return passed => {
			const done = finish(passed);
			next.resolve(done);
			return done;
		};
	});
	return async (outcomes: number, successes: number) => {
		await next.promise;
		next = Promise.withResolvers<void>();
		expect(rewards.stats().byKind).toEqual([{ kind: "diagnostics", outcomes, successes }]);
	};
}

const bad = "export const equal = left == right;\n";
const good = "export const equal = left === right;\n";

describe("diagnostic reward evidence", () => {
	it("uses actual glob targets and their individual verdicts, never a missing server or a partial report", async () => {
		const writer = new WriteTool(tools);
		await writer.execute("a", { path: "src/a.ts", content: bad });
		await writer.execute("b", { path: "src/b.ts", content: good });
		await writer.execute("other", { path: "outside.ts", content: good });
		const lsp = new LspTool(tools);
		await lsp.execute("missing", { action: "diagnostics", file: "src/b.ts" });
		await lsp.execute("empty", { action: "diagnostics", file: "absent/*.ts" });
		const rule = equalityRule();
		const missing: ServerConfig = {
			...rule,
			command: "biome",
			resolvedCommand: root.join("nonexistent-biome"),
			createClient: BiomeClient.create,
		};
		useLspConfig({ servers: { rule, missing } });
		await lsp.execute("partial", { action: "diagnostics", file: "src/b.ts" });
		expect(rewards.stats().outcomes).toBe(0);
		useLspConfig({ servers: { rule } });
		const result = await lsp.execute("glob", { action: "diagnostics", file: "src/*.ts" });
		expect(result.details?.success).toBe(true);
		expect(rewards.stats().byKind).toEqual([{ kind: "diagnostics", outcomes: 2, successes: 1 }]);
		await lsp.execute("repeat", { action: "diagnostics", file: "src/a.ts" });
		expect(rewards.stats().outcomes).toBe(2);
	});

	it("journals inline checks before crediting them and never treats a deduplicated error as a repair", async () => {
		const waitForLedger = watchOutcomes();
		useLspConfig({ servers: { rule: equalityRule() } });
		const writer = new WriteTool(tools);
		const path = "compare.ts";
		await writer.execute("write", { path, content: bad });
		await waitForLedger(1, 0);
		const repeat = await writer.execute("repeat", { path, content: bad.replace("left", "other") });
		expect(repeat.details?.diagnostics?.messages).toEqual([]);
		await waitForLedger(2, 0);
		await new EditTool(tools, "replace").execute("fix", {
			path,
			old_string: bad.replace("left", "other").trim(),
			new_string: good.trim(),
		});
		await waitForLedger(3, 1);
		expect(rewards.stats().estimates).toContainEqual(expect.objectContaining({ key: "repair:ts", samples: 2 }));
	});

	it("credits late errors after return but not a late answer superseded by a native AST apply", async () => {
		const waitForLedger = watchOutcomes();
		const release = Promise.withResolvers<void>();
		const queued = Promise.withResolvers<DeferredDiagnosticsEntry>();
		const queue = new ToolChoiceQueue();
		const session: ToolSession = {
			...tools,
			queueDeferredDiagnostics: queued.resolve,
			getToolChoiceQueue: () => queue,
		};
		useLspConfig({ servers: { slow: equalityRule(release.promise) } });
		const result = await new WriteTool(session).execute("write", { path: "late.ts", content: bad });
		expect(result.details?.diagnostics).toBeUndefined();
		expect(rewards.stats().outcomes).toBe(0);
		release.resolve();
		expect((await queued.promise).errored).toBe(true);
		await waitForLedger(1, 0);

		const next = Promise.withResolvers<void>();
		const stale = Promise.withResolvers<DeferredDiagnosticsEntry>();
		const observed = vi.spyOn(feedback, "recordDiagnosticResult");
		useLspConfig({ servers: { pending: equalityRule(next.promise) } });
		const path = root.join("changed.ts");
		await Bun.write(path, good);
		await new EditTool({ ...session, queueDeferredDiagnostics: stale.resolve }, "replace").execute("edit", {
			path,
			old_string: good.trim(),
			new_string: bad.trim(),
		});
		await new AstEditTool(session).execute("preview", {
			paths: [path],
			ops: [{ pat: "$A == $B", out: "$A === $B" }],
		});
		await queue.peekPendingInvoker()!({ action: "apply", reason: "require strict equality" });
		next.resolve();
		expect((await stale.promise).isStale()).toBe(true);
		expect(await Bun.file(path).text()).toBe(good);
		expect(observed).not.toHaveBeenCalled();
	});

	it("does not let a rejected prediction, settlement or observer break diagnostics or a committed write", async () => {
		useLspConfig({ servers: { rule: equalityRule() } });
		vi.spyOn(feedback, "recordDiagnosticResult").mockImplementation(() => {
			throw new Error("ledger closed");
		});
		const path = "observed.ts";
		const result = await new WriteTool(tools).execute("write", { path, content: bad });
		expect(result.details?.diagnostics?.errored).toBe(true);
		expect(await Bun.file(root.join(path)).text()).toBe(bad);
		vi.spyOn(feedback, "beginRewardCheck")
			.mockRejectedValueOnce(new Error("cannot predict"))
			.mockResolvedValueOnce(async () => {
				throw new Error("cannot settle");
			});
		const lsp = new LspTool(tools);
		for (const id of ["predict", "settle"]) {
			const checked = await lsp.execute(id, { action: "diagnostics", file: path });
			expect(checked.content[0]).toMatchObject({ text: expect.stringContaining("Use strict equality") });
		}
		expect(rewards.stats().outcomes).toBe(0);
	});

	it("uses the actual workspace checker status and limits credit to its language", async () => {
		const writer = new WriteTool(tools);
		await writer.execute("ts", { path: "compare.ts", content: bad });
		await writer.execute("py", { path: "other.py", content: "other = True\n" });
		await Bun.write(root.join("tsconfig.json"), "{}");
		const lsp = new LspTool(tools);
		const original = process.env.TSRS_BINARY;
		try {
			process.env.TSRS_BINARY = writeFakeExecutable(root.path(), "checker", "process.exit(2);");
			await lsp.execute("crash", { action: "diagnostics", file: "*" });
			expect(rewards.stats().outcomes).toBe(0);
			process.env.TSRS_BINARY = writeFakeExecutable(
				root.path(),
				"compiler",
				`
				if (process.argv[2] !== "--noEmit") process.exit(3);
				if ((await Bun.file("compare.ts").text()).includes("left")) {
					process.stdout.write("compare.ts(1,22): error TS2304: Cannot find name 'left'.\\n");
					process.exit(2);
				}
			`,
			);
			await lsp.execute("workspace", { action: "diagnostics", file: "*" });
			expect(rewards.stats().byKind).toEqual([{ kind: "diagnostics", outcomes: 1, successes: 0 }]);
			expect(rewards.stats().estimates.map(item => item.key)).not.toContain("write:py");
			await writer.execute("fix", { path: "compare.ts", content: "export const equal = true;\n" });
			await lsp.execute("recheck", { action: "diagnostics", file: "*" });
			expect(rewards.stats().byKind).toEqual([{ kind: "diagnostics", outcomes: 2, successes: 1 }]);
		} finally {
			restoreEnvValue("TSRS_BINARY", original);
		}
	});
});
