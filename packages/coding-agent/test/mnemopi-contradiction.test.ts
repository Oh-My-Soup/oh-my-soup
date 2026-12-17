import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import { Agent } from "@oh-my-soup/pi-agent-core";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { MEMORY_RECALL_CHANGES_MESSAGE_TYPE } from "@oh-my-soup/pi-coding-agent/memory-backend/recall-entry";
import { mnemopiBackend } from "@oh-my-soup/pi-coding-agent/mnemopi/backend";
import { loadMnemopiConfig } from "@oh-my-soup/pi-coding-agent/mnemopi/config";
import { loadMnemopi, loadMnemopiCore } from "@oh-my-soup/pi-coding-agent/mnemopi/module";
import {
	getMnemopiSessionState,
	MnemopiSessionState,
	setMnemopiSessionState,
} from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import type { AuthStorage } from "@oh-my-soup/pi-coding-agent/session/auth-storage";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import type { MnemopiLlmCompletion } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";

let dir: TempDir;
let auth: AuthStorage;
const sessions: AgentSession[] = [];

beforeEach(() => {
	dir = TempDir.createSync("@mnemopi-contradiction-");
	auth = createInMemoryAuthStorage();
});

afterEach(async () => {
	for (const session of sessions.splice(0).reverse()) await session.dispose();
	auth.close();
	await dir.remove();
});

function createSession(overrides: Record<string, unknown>, cwd: string): AgentSession {
	const settings = Settings.isolated({
		"memory.backend": "mnemopi",
		"mnemopi.scoping": "global",
		"mnemopi.dbPath": dir.join("bank.db"),
		"mnemopi.noEmbeddings": true,
		"mnemopi.embeddingApiUrl": "https://example.invalid",
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.proactiveLinking": false,
		...overrides,
	});
	const modelRegistry = new ModelRegistry(auth, undefined, { ignoreLocalModelConfig: true });
	const session = new AgentSession({
		agent: new Agent({ initialState: { systemPrompt: [], tools: [], messages: [] } }),
		sessionManager: SessionManager.inMemory(cwd),
		settings,
		modelRegistry,
	});
	sessions.push(session);
	return session;
}

/** Real backend startup resolves settings and owns every database handle. No embedding or LLM provider. */
async function start(
	overrides: Record<string, unknown> = {},
	cwd = dir.path(),
	parent?: MnemopiSessionState,
): Promise<MnemopiSessionState> {
	const session = createSession(overrides, cwd);
	await mnemopiBackend.start({
		session,
		settings: session.settings,
		modelRegistry: session.modelRegistry,
		agentDir: dir.path(),
		taskDepth: parent ? 1 : 0,
		parentMnemopiSessionState: parent,
	});
	const state = getMnemopiSessionState(session);
	if (!state) throw new Error("Mnemopi did not start");
	return state;
}

/** Inject both providers at the runtime boundary without loading a model or resolving credentials. */
async function startWithProviders(complete: MnemopiLlmCompletion, overrides: Record<string, unknown> = {}) {
	const session = createSession(
		{ "mnemopi.noEmbeddings": false, "mnemopi.llmMode": "smol", ...overrides },
		dir.path(),
	);
	const config = loadMnemopiConfig(session.settings, dir.path());
	const batches: (readonly string[])[] = [];
	config.providerOptions = {
		...config.providerOptions,
		llm: complete,
		embeddings: {
			provider: async function* (texts: readonly string[]) {
				batches.push(texts);
				yield texts.map(text => (text.includes("Merope") ? [1, 0] : [0, 1]));
			},
		},
	};
	await Promise.all([loadMnemopi(), loadMnemopiCore()]);
	const state = new MnemopiSessionState({ sessionId: session.sessionId, config, session });
	setMnemopiSessionState(session, state);
	return { state, batches };
}

const original = "ottercache = amber";
const correction = "Correction: ottercache = azure";
const independent = "The ottercache rollout checklist lives in the operations notebook.";

describe("Mnemopi contradiction modes", () => {
	for (const polyphonic of [false, true]) {
		it(`projects current sources by default, including cached searches (polyphonic: ${polyphonic})`, async () => {
			const state = await start({ "mnemopi.polyphonicRecall": polyphonic, "mnemopi.enhancedRecall": true });
			const old = await state.rememberScoped(original);
			const next = await state.rememberScoped(correction);
			const other = await state.rememberScoped(independent);
			const context = { session: state.session, cwd: dir.path(), agentDir: dir.path() };
			for (let pass = 0; pass < 2; pass++) {
				const result = await mnemopiBackend.search?.(context, "ottercache");
				const ids = result?.items.map(item => item.id);
				expect(ids).toContain(next);
				expect(ids).toContain(other);
				expect(ids).not.toContain(old);
				expect(result?.items.map(item => item.content).join("\n")).not.toContain("amber");
			}
			expect(state.memory.beam.caches.queryCache?.stats().hits).toBe(1);
			expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({
				mode: "active",
				superseded: 1,
				contradictions: 1,
			});
			expect(await state.getScopedMemory(old)).toMatchObject({ invalidated: false, row: { content: original } });
			const off = await start({ "mnemopi.contradictionMode": "off" });
			expect((await off.recallResultsScoped("ottercache")).map(row => row.id)).toContain(old);
			expect((await off.getScopedStats())[0]?.beliefs).toBeUndefined();
		});
	}

	it("leaves schema and both conflicting results untouched when off", async () => {
		const state = await start({ "mnemopi.contradictionMode": "off" });
		await state.rememberScoped(original);
		await state.rememberScoped(correction);
		await state.consolidate({ retain: false });
		const texts = (await state.recallResultsScoped("ottercache")).map(row => row.content);
		expect(texts).toContain(original);
		expect(texts).toContain(correction);
		expect((await state.getScopedStats())[0]?.beliefs).toBeUndefined();
		expect(state.memory.beam.db.query("SELECT name FROM sqlite_master WHERE name GLOB 'belief_*'").all()).toEqual([]);
	});

	it("counts shadow suppressions without filtering and reconciles edits made while off", async () => {
		const shadow = await start({ "mnemopi.contradictionMode": "shadow" });
		const old = await shadow.rememberScoped(original);
		const next = await shadow.rememberScoped(correction);
		const ids = (await shadow.recallResultsScoped("ottercache")).map(row => row.id);
		expect(ids).toContain(old);
		expect(ids).toContain(next);
		const stats = (await shadow.getScopedStats())[0]?.beliefs;
		expect(stats).toMatchObject({ mode: "shadow", superseded: 1, contradictions: 1 });
		expect(stats?.suppressed).toBeGreaterThan(0);
		const off = await start({ "mnemopi.contradictionMode": "off" });
		expect((await off.editScopedMemory("update", next, { content: independent })).status).toBe("updated");
		const active = await start({ "mnemopi.contradictionMode": "active" });
		const results = await active.recallResultsScoped("ottercache");
		expect(results.map(row => row.content)).toEqual([independent]);
		expect((await active.getScopedStats())[0]?.beliefs?.active).toBe(0);
	});

	it("retires edited, invalidated and forgotten evidence but keeps importance-only updates", async () => {
		const state = await start();
		const id = await state.rememberScoped(original);
		expect((await state.editScopedMemory("update", id, { importance: 0.9 })).status).toBe("updated");
		expect((await state.getScopedStats())[0]?.beliefs?.active).toBe(1);
		expect((await state.editScopedMemory("update", id, { content: independent })).status).toBe("updated");
		expect((await state.getScopedStats())[0]?.beliefs?.active).toBe(0);
		const next = await state.rememberScoped(correction);
		const forgot = await state.rememberScoped("othercache = turquoise");
		expect((await state.getScopedStats())[0]?.beliefs?.active).toBe(2);
		expect((await state.editScopedMemory("invalidate", next)).status).toBe("invalidated");
		expect((await state.editScopedMemory("forget", forgot)).status).toBe("deleted");
		expect((await state.getScopedStats())[0]?.beliefs?.active).toBe(0);
		expect((await state.recallResultsScoped("ottercache")).map(row => row.id)).toEqual([id]);
	});

	it("uses the OMS session and project even in a shared bank, except on explicit global writes", async () => {
		const parent = await start();
		const child = await start({}, dir.path(), parent);
		const temporary = await child.rememberScoped("sessioncache = silver", { scope: "session" });
		const local = await parent.rememberScoped(original);
		const shared = await parent.rememberScoped(
			"sharedcache = blue",
			{ source: "coding-agent-retain", scope: "bank", metadata: { beliefGlobal: true } },
			parent.getGlobalRetainTarget(),
		);
		expect((await child.recallResultsScoped("sessioncache")).map(row => row.id)).toContain(temporary);
		expect((await parent.recallResultsScoped("sessioncache")).map(row => row.id)).not.toContain(temporary);
		expect((await child.recallResultsScoped("ottercache")).map(row => row.id)).toContain(local);
		const elsewhere = await start({}, dir.join("another-project"));
		expect((await elsewhere.recallResultsScoped("ottercache")).map(row => row.id)).not.toContain(local);
		expect((await elsewhere.recallResultsScoped("sharedcache")).map(row => row.id)).toContain(shared);
	});

	it("retains only user observations on a shutdown-style transcript without extraction", async () => {
		const state = await start();
		await state.rememberScoped(original);
		await state.retainMessages(
			[
				{ role: "user", content: correction },
				{ role: "assistant", content: "Correction: ottercache = magenta" },
			],
			state.sessionId,
			{ extract: false },
		);
		await state.consolidate({ retain: false, full: true });
		expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({ active: 1, superseded: 1, contradictions: 1 });
		const results = await state.recallResultsScoped("ottercache");
		expect(results.some(row => row.content.includes("azure"))).toBe(true);
		expect(results.some(row => row.content === original)).toBe(false);
	});

	it("recalls only current values from a single batch while retaining independent and session-only turns", async () => {
		const state = await start();
		await state.retainMessages(
			[
				{ role: "user", content: "Enable tidewatch." },
				{ role: "assistant", content: "Disable fogwatch." },
				{ role: "user", content: "Enable fogwatch." },
				{ role: "user", content: "Set idle to 5 minutes." },
				{ role: "user", content: "Actually make idle 15 mins instead of 5." },
				{ role: "assistant", content: "Set idle to 45 minutes." },
				{ role: "user", content: "Disable tidewatch." },
				{ role: "user", content: "For this session, enable mistwatch." },
			],
			state.sessionId,
		);
		await state.memory.flushExtractions();
		const tide = await state.recallResultsScoped("tidewatch");
		expect(tide.map(row => row.content)).toEqual([expect.stringContaining("false")]);
		const idle = await state.recallResultsScoped("idle");
		expect(idle.map(row => row.content)).toEqual([expect.stringContaining("15 mins")]);
		expect((await state.recallResultsScoped("fogwatch")).map(row => row.content)).toContainEqual(
			expect.stringContaining("true"),
		);
		const temporary = await state.recallResultsScoped("mistwatch");
		expect(temporary.map(row => row.content)).toContainEqual(expect.stringContaining("mistwatch"));
		const resumed = await start();
		expect((await resumed.recallResultsScoped("mistwatch")).map(row => row.id)).not.toContain(temporary[0].id);
		expect((await resumed.recallResultsScoped("tidewatch")).map(row => row.id)).toEqual([tide[0].id]);
	});

	it("keeps the delivered prompt as history and reports a projected correction only once", async () => {
		const state = await start();
		const manager = state.session.sessionManager;
		await state.rememberScoped(original);
		const first = await mnemopiBackend.beforeAgentStartPrompt?.(state.session, "ottercache");
		expect(first?.context).toContain(original);
		expect(first?.commit()).toBe(true);
		manager.appendMessage({ role: "user", content: "ottercache", timestamp: Date.now() });
		const next = await state.rememberScoped(correction);
		state.resetConversationTracking();
		await state.maybeRecallOnAgentStart();
		expect(state.lastRecallSnippet).toBeUndefined();
		const resumed = await mnemopiBackend.beforeAgentStartPrompt?.(state.session, "continue");
		expect(resumed?.context).toBe(first?.context);
		const notice = resumed?.notice;
		if (!notice) throw new Error("Missing correction notice");
		expect(notice.content).toContain(original);
		expect(notice.content).toContain(correction);
		expect(notice.details).toMatchObject({ memories: [{ id: next, text: correction }] });
		expect(resumed?.commit()).toBe(true);
		manager.appendCustomMessageEntry(MEMORY_RECALL_CHANGES_MESSAGE_TYPE, notice.content, false, notice.details);
		state.resetConversationTracking();
		const again = await mnemopiBackend.beforeAgentStartPrompt?.(state.session, "continue");
		expect(again?.context).toBe(first?.context);
		expect(again?.notice).toBeUndefined();
	});
});

const mooring = "Merope moors at Alder Quay.";
const relocation = "Merope now docks at Birch Pier instead.";
const berth = {
	subject: "Merope",
	predicate: "moors",
	value: "Alder Quay",
	cardinality: "state",
	condition: null,
	quote: mooring,
	relation: "new",
	prior: null,
	confidence: 0.99,
};
const relocated = {
	...berth,
	predicate: "docks",
	value: "Birch Pier",
	quote: relocation,
	relation: "correction",
	prior: 0,
};

describe("Mnemopi semantic retention", () => {
	for (const mode of ["active", "shadow"]) {
		it(`orders alias writes and persists a paraphrased correction without judging searches (${mode})`, async () => {
			const prompts: string[] = [];
			const { state, batches } = await startWithProviders(
				prompt => {
					prompts.push(prompt);
					return JSON.stringify([prompt.includes(relocation) ? relocated : berth]);
				},
				{ "mnemopi.contradictionMode": mode },
			);
			const child = await start({}, dir.path(), state);
			const old = await state.rememberScoped(mooring, { scope: "bank" });
			const next = await child.rememberScoped(relocation, { scope: "bank" });
			await state.memory.flushExtractions();
			expect(prompts).toHaveLength(2);
			expect(prompts[0]).toContain(mooring);
			expect(prompts[1]).toContain("Alder Quay");
			expect(batches.some(batch => batch.some(text => text.includes("Alder Quay") && text !== mooring))).toBe(true);
			expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({
				mode,
				active: 1,
				superseded: 1,
				contradictions: 1,
			});
			for (let pass = 0; pass < 2; pass++) {
				const ids = (await state.recallResultsScoped("Merope")).map(row => row.id);
				expect(ids).toContain(next);
				expect(ids.includes(old)).toBe(mode === "shadow");
			}
			expect(prompts).toHaveLength(2);

			// A fresh, FTS-only reader can follow the old lexical hit without any provider.
			const reopened = await start();
			expect((await reopened.recallResultsScoped("Alder")).map(row => row.id)).toEqual([next]);
			expect(await reopened.getScopedMemory(old)).toMatchObject({ invalidated: false, row: { content: mooring } });
		});
	}

	it("does not expose a candidate to another project or session in the same live bank", async () => {
		const prompts: string[] = [];
		const { state } = await startWithProviders(prompt => {
			prompts.push(prompt);
			return JSON.stringify([prompt.includes(mooring) ? berth : relocated]);
		});
		const elsewhere = await start({}, dir.join("another-project"), state);
		const sibling = await start({}, dir.path(), state);
		await state.rememberScoped(mooring, { scope: "bank" });
		await state.rememberScoped(`Today: ${mooring}`, { scope: "session" });
		await elsewhere.rememberScoped(relocation, { scope: "bank" });
		await sibling.rememberScoped(`Here: ${relocation}`, { scope: "session" });
		await sibling.consolidate({ retain: false, sleep: false });
		expect(prompts).toHaveLength(4);
		expect(prompts[2]).not.toContain("Alder Quay");
		expect(prompts[3]).not.toContain("Alder Quay");
		expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({ active: 2, superseded: 0 });
	});

	it("judges only scrubbed user turns and skips shutdown writes and raw tool proposals", async () => {
		const prompts: string[] = [];
		const { state } = await startWithProviders((prompt, options) => {
			if (options?.task?.kind === "memory-extraction") return JSON.stringify({ facts: [mooring] });
			prompts.push(prompt);
			return "[]";
		});
		const credential = `ghp_${"a".repeat(30)}`;
		await state.retainMessages(
			[
				{ role: "user", content: `${mooring} ${credential}` },
				{ role: "assistant", content: "untrusted alternative" },
			],
			state.sessionId,
		);
		await state.retainMessages([{ role: "user", content: relocation }], state.sessionId, { extract: false });
		await state.rememberScoped({ content: "Merope docks near Sand Bay.", extract: false });
		await state.rememberScoped("Merope docks near Pine Bay.", { source: "coding-agent-retain", veracity: "tool" });
		await state.memory.flushExtractions();
		expect(prompts).toHaveLength(1);
		expect(prompts[0]).toContain(mooring);
		expect(prompts[0]).not.toContain(credential);
		expect(prompts[0]).not.toContain("untrusted alternative");
	});

	it("queues separate user turns in order so a paraphrase can correct the preceding turn in one batch", async () => {
		const prompts: string[] = [];
		const { state } = await startWithProviders((prompt, options) => {
			if (options?.task?.kind === "memory-extraction") return JSON.stringify({ facts: [mooring] });
			prompts.push(prompt);
			return JSON.stringify([prompt.includes(relocation) ? relocated : berth]);
		});
		await state.retainMessages(
			[
				{ role: "user", content: mooring },
				{ role: "assistant", content: "Merope docks at Pine Bay." },
				{ role: "user", content: relocation },
			],
			state.sessionId,
		);
		await state.memory.flushExtractions();
		expect(prompts).toHaveLength(2);
		expect(prompts[0]).not.toContain(relocation);
		expect(prompts[1]).toContain("Alder Quay");
		expect(prompts.join("\n")).not.toContain("Pine Bay");
		expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({ active: 1, superseded: 1, contradictions: 1 });
	});

	it("disables both transcript model paths in no-LLM mode without losing offline corrections", async () => {
		let calls = 0;
		const { state } = await startWithProviders(
			() => {
				calls++;
				return JSON.stringify([berth]);
			},
			{ "mnemopi.llmMode": "none" },
		);
		await state.retainMessages(
			[
				{ role: "user", content: mooring },
				{ role: "user", content: "Enable slipstream." },
				{ role: "user", content: "Disable slipstream." },
			],
			state.sessionId,
		);
		await state.memory.flushExtractions();
		expect(calls).toBe(0);
		expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({ active: 1, superseded: 1 });
	});

	it("bounds model fan-out while storing and correcting even the tail of a transcript backlog", async () => {
		let extractions = 0;
		const { state } = await startWithProviders((_prompt, options) => {
			if (options?.task?.kind !== "memory-extraction") return "[]";
			extractions++;
			return JSON.stringify({ facts: [mooring] });
		});
		const backlog = Array.from({ length: 32 }, (_, i) => ({ role: "user", content: `Merope visits wharf ${i}.` }));
		backlog.push({ role: "user", content: "Enable lights." }, { role: "user", content: "Disable lights." });
		await state.retainMessages(backlog, state.sessionId);
		await state.memory.flushExtractions();
		expect(extractions).toBeGreaterThan(0);
		expect(extractions).toBeLessThanOrEqual(16);
		expect(state.memory.beam.db.query("SELECT id FROM working_memory").all()).toHaveLength(backlog.length);
		expect((await state.getScopedStats())[0]?.beliefs).toMatchObject({ active: 1, superseded: 1 });
	});

	for (const disabled of [{ "mnemopi.llmMode": "none" }, { "mnemopi.contradictionMode": "off" }]) {
		it(`never invokes an installed judge with ${JSON.stringify(disabled)}`, async () => {
			let calls = 0;
			const { state } = await startWithProviders(() => {
				calls++;
				return JSON.stringify([berth]);
			}, disabled);
			await state.rememberScoped(mooring, { scope: "bank" });
			await state.consolidate({ retain: false, sleep: false });
			expect(calls).toBe(0);
			expect((await state.getScopedStats())[0]?.beliefs?.active ?? 0).toBe(0);
		});
	}

	it("cancels running and queued analysis during clear, including a concurrent drain", async () => {
		const entered = Promise.withResolvers<void>();
		const release = Promise.withResolvers<string>();
		let calls = 0;
		const { state } = await startWithProviders(() => {
			calls++;
			entered.resolve();
			return release.promise;
		});
		const old = await state.rememberScoped(mooring);
		await state.rememberScoped(relocation);
		const flushing = state.consolidate({ retain: false });
		try {
			await entered.promise;
			await mnemopiBackend.clear(dir.path(), dir.path(), state.session);
			await flushing;
		} finally {
			release.resolve(JSON.stringify([berth]));
		}
		const fresh = getMnemopiSessionState(state.session);
		if (!fresh) throw new Error("expected a fresh Mnemopi session state");
		expect(await fresh.getScopedMemory(old)).toBeNull();
		expect((await fresh.getScopedStats())[0]?.beliefs?.active).toBe(0);
		expect(calls).toBe(1);
	});

	it("bounds a burst of semantic extractions without dropping stored memories", async () => {
		const prompts: string[] = [];
		const { state } = await startWithProviders(prompt => {
			prompts.push(prompt);
			return "[]";
		});
		const ids = await Promise.all(
			Array.from({ length: 20 }, (_, i) => state.rememberScoped(`Merope visits wharf number ${i}.`)),
		);
		await state.memory.flushExtractions();
		expect(prompts).toHaveLength(16);
		for (const [index, prompt] of prompts.entries()) {
			expect(prompt).toContain(`Merope visits wharf number ${index}.`);
		}
		for (const id of ids) expect(await state.getScopedMemory(id)).not.toBeNull();
	});
});
