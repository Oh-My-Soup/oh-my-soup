import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import { Agent } from "@oh-my-soup/pi-agent-core";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { cfgMemoryBackend } from "@oh-my-soup/pi-coding-agent/memory-backend/settings";
import { mnemopiBackend } from "@oh-my-soup/pi-coding-agent/mnemopi/backend";
import { rewardMemoryKey } from "@oh-my-soup/pi-coding-agent/mnemopi/reward-session";
import { cfgMnemopiRewardMode } from "@oh-my-soup/pi-coding-agent/mnemopi/settings";
import { getMnemopiSessionState, type MnemopiSessionState } from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import type { AuthStorage } from "@oh-my-soup/pi-coding-agent/session/auth-storage";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { MemoryRecallTool } from "@oh-my-soup/pi-coding-agent/tools/memory-recall";
import { MemoryRetainTool } from "@oh-my-soup/pi-coding-agent/tools/memory-retain";
import { RewardLedger } from "@oh-my-soup/pi-mnemopi/core/rewards";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";
import { beginRewardCheck } from "../src/mnemopi/reward-check";

const query = "ottercache eviction";
const snippet = "cache.evictExpiredEntries()";
const content = `For ${query} call \`${snippet}\` before insertion.`;
let root: TempDir;
let auth: AuthStorage;
const sessions: AgentSession[] = [];

beforeEach(() => {
	root = TempDir.createSync("@mnemopi-reward-recall-");
	auth = createInMemoryAuthStorage();
});

afterEach(async () => {
	for (const session of sessions.splice(0).reverse()) await session.dispose();
	auth.close();
	await root.remove();
});

async function start(parent?: MnemopiSessionState) {
	const settings = Settings.isolated({
		"memory.backend": "mnemopi",
		"mnemopi.scoping": "global",
		"mnemopi.dbPath": root.join("bank.db"),
		"mnemopi.noEmbeddings": true,
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.contradictionMode": "off",
		"mnemopi.polyphonicRecall": false,
		"mnemopi.enhancedRecall": false,
		"mnemopi.proactiveLinking": false,
	});
	const session = new AgentSession({
		agent: new Agent({ initialState: { systemPrompt: [], tools: [], messages: [] } }),
		sessionManager: SessionManager.inMemory(root.path()),
		modelRegistry: new ModelRegistry(auth, undefined, { ignoreLocalModelConfig: true }),
		settings,
	});
	sessions.push(session);
	await mnemopiBackend.start({
		session,
		settings,
		modelRegistry: session.modelRegistry,
		agentDir: root.path(),
		taskDepth: parent ? 1 : 0,
		parentMnemopiSessionState: parent,
	});
	const state = getMnemopiSessionState(session);
	if (!state) throw new Error("Mnemopi did not start");
	const tools: ToolSession = {
		settings,
		cwd: root.path(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		getSessionId: () => session.sessionId,
		getMnemopiSessionState: () => getMnemopiSessionState(session),
	};
	return { state, tools };
}

/** Observe attribution through the next prediction, not private delivery bookkeeping. */
async function retain(state: MnemopiSessionState, tools: ToolSession, scope: "project" | "global" = "project") {
	await new MemoryRetainTool(tools).execute("retain", { items: [{ content, scope }] });
	const [hit] = await state.recallResultsScoped(query);
	if (!hit || hit.content !== content) throw new Error("Expected the full retained lesson in recall");
	const { bank } = state.getScopedRetainTarget();
	const ledger = new RewardLedger(state.memory.beam.db, bank, root.path());
	const key = rewardMemoryKey(bank, hit.id, content);
	return { id: hit.id, prediction: () => ledger.predict([{ kind: "memory", key }])[0]!.expected };
}

function begin(state: MnemopiSessionState, revision: string) {
	const after = `${snippet};\n`;
	const rewards = state.rewards;
	rewards?.recordChange({ path: root.join("cache.ts"), tool: "edit", before: "", after });
	const settle = rewards?.begin("cache.ts", after, Bun.SHA256.hash(revision, "hex"), Bun.SHA256.hash(query, "hex"));
	if (!settle) throw new Error("Expected a fresh verification attempt");
	return settle;
}

describe("Mnemopi reward delivery", () => {
	it("credits the owner's explicit recall, not internal collection, compaction or another session's lookup", async () => {
		const { state, tools } = await start();
		const { prediction, id } = await retain(state, tools);
		const child = await start(state);
		expect(child.state.rewards).toBeUndefined();
		expect((await child.state.getScopedStats())[0]?.rewards).toBeUndefined();
		await new MemoryRecallTool(child.tools).execute("child", { query });
		await new MemoryRecallTool({ ...tools, getSessionId: () => child.state.sessionId }).execute("advisor", { query });
		await state.collectScopedRecallResults(query, { project: root.path(), sessionId: child.state.sessionId });
		await state.recallForCompaction([{ role: "user", content: query, timestamp: Date.now() }]);
		begin(state, "internal")(true);
		expect(prediction()).toBe(0.5);

		const result = await new MemoryRecallTool(tools).execute("owner", { query });
		expect(result.content[0]).toMatchObject({ type: "text", text: expect.stringContaining(content) });
		begin(state, "owner")(true);
		expect(prediction()).toBeGreaterThan(0.5);
		expect((await state.getScopedStats())[0]?.rewards).toMatchObject({ mode: "shadow", outcomes: 2, successes: 2 });
		cfgMnemopiRewardMode.override(tools.settings, "off");
		expect((await child.state.editScopedMemory("forget", id)).status).toBe("deleted");
		expect(prediction()).toBe(0.5);
	});

	it.each([
		{
			route: "unchanged caller",
			specifier: "./pkg/src/api",
			link: "pkg/src/api.ts",
			source: 'export { insert } from "./cache";',
			passed: true,
		},
		{
			route: "workspace export",
			specifier: "@project/store/api",
			link: "pkg/package.json",
			source: JSON.stringify({ name: "@project/store", exports: { "./api": "./src/cache.ts" } }),
			passed: false,
		},
	])("links a test via a stable $route across repeated recall, but not for trials", async row => {
		const { state, tools } = await start();
		const { prediction } = await retain(state, tools);
		const recall = new MemoryRecallTool(tools);
		await recall.execute("first", { query });
		const file = root.join("pkg/src/cache.ts");
		const after = `export function insert(cache) { ${snippet}; }`;
		await Bun.write(file, after);
		const link = root.join(row.link);
		await Bun.write(link, row.source);
		await Bun.write(root.join("storage.test.ts"), `import { insert } from "${row.specifier}";`);
		state.rewards!.recordChange({ path: file, tool: "edit", before: "", after });
		const check = {
			kind: "test" as const,
			cwd: root.path(),
			tests: ["storage.test.ts"],
			selection: "bun test ./storage.test.ts",
		};
		const stale = await beginRewardCheck(tools, check);
		await Bun.write(link, row.source.replace("cache", "other"));
		await stale!(true);
		expect(state.rewards!.stats().outcomes).toBe(0);
		expect(await beginRewardCheck(tools, check)).toBeUndefined();
		await Bun.write(link, row.source);
		const finish = await beginRewardCheck(tools, check);
		await recall.execute("second", { query });
		await finish!(row.passed);
		if (row.passed) expect(prediction()).toBeGreaterThan(0.5);
		else expect(prediction()).toBeLessThan(0.5);
		expect(state.rewards!.stats()).toMatchObject({ outcomes: 1, memoryOutcomes: 1, eligibleMemoryOutcomes: 0 });
	});

	it("waits for a full prompt commit and does not credit a transcript replay", async () => {
		const { state, tools } = await start();
		const { prediction, id } = await retain(state, tools);
		const clipped = await state.beforeAgentStartPrompt(
			query,
			undefined,
			block => `${block.slice(0, block.indexOf(snippet))}…`,
		);
		expect(clipped?.context).toContain(query);
		expect(clipped?.commit()).toBe(true);
		begin(state, "clipped")(true);
		expect(prediction()).toBe(0.5);
		state.resetConversationTracking();
		const controller = new AbortController();
		const aborted = await state.beforeAgentStartPrompt(query, controller.signal);
		controller.abort();
		aborted?.commit();
		begin(state, "aborted")(true);
		expect(prediction()).toBe(0.5);
		state.resetConversationTracking();
		const fresh = await state.beforeAgentStartPrompt(query);
		expect(fresh?.context).toContain(content);
		begin(state, "staged")(true);
		expect(prediction()).toBe(0.5);
		expect(fresh?.commit()).toBe(true);
		begin(state, "delivered")(true);
		const earned = prediction();
		expect(earned).toBeGreaterThan(0.5);

		state.session.sessionManager.appendMessage({ role: "user", content: query, timestamp: Date.now() });
		state.resetConversationTracking();
		const replay = await state.beforeAgentStartPrompt("continue");
		expect(replay?.context).toBe(fresh?.context);
		expect(replay?.commit()).toBe(true);
		begin(state, "replayed")(false);
		expect(prediction()).toBeCloseTo(earned);
		expect((await state.editScopedMemory("update", id, { content: "A different eviction policy." })).status).toBe(
			"updated",
		);
		expect(prediction()).toBe(0.5);
	});

	it("never attributes an explicit global lesson even when the project shares its bank", async () => {
		const { state, tools } = await start();
		const { prediction } = await retain(state, tools, "global");
		await new MemoryRecallTool(tools).execute("global", { query });
		begin(state, "global")(true);
		expect((await state.getScopedStats())[0]?.rewards?.outcomes).toBe(1);
		expect(prediction()).toBe(0.5);
	});

	it("drops in-flight outcomes on opt-out, backend change, session change, reset and clear", async () => {
		const { state, tools } = await start();
		const { settings } = tools;
		const off = begin(state, "off");
		cfgMnemopiRewardMode.override(settings, "off");
		expect(state.rewards).toBeUndefined();
		expect((await state.getScopedStats())[0]?.rewards).toBeUndefined();
		cfgMnemopiRewardMode.override(settings, "auto");
		off(true);
		const backend = begin(state, "backend");
		cfgMemoryBackend.override(settings, "off");
		cfgMemoryBackend.override(settings, "mnemopi");
		backend(true);
		const rekeyed = begin(state, "rekeyed");
		state.setSessionId("another-session");
		state.setSessionId(state.session.sessionId);
		rekeyed(true);
		const reset = begin(state, "reset");
		state.resetConversationTracking();
		reset(true);
		expect((await state.getScopedStats())[0]?.rewards).toMatchObject({ mode: "auto", outcomes: 0 });
		begin(state, "current")(true);
		expect((await state.getScopedStats())[0]?.rewards?.outcomes).toBe(1);
		const cleared = begin(state, "clear");
		await mnemopiBackend.clear(root.path(), root.path(), state.session);
		cleared(true);
		expect(state.rewards).toBeUndefined();
		expect((await tools.getMnemopiSessionState?.()?.getScopedStats())?.[0]?.rewards?.outcomes).toBe(0);
	});
});
