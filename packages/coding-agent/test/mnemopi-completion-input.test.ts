import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import { Agent } from "@oh-my-soup/pi-agent-core";
import { Effort } from "@oh-my-soup/pi-catalog/effort";
import { TempDir } from "@oh-my-soup/pi-utils";
import { cfgOffline } from "../src/config/auxiliary-model-policy";
import { ModelRegistry } from "../src/config/model-registry";
import { Settings } from "../src/config/settings";
import { mnemopiBackend, resolveMemoryCompletionInput } from "../src/mnemopi/backend";
import { cfgMnemopiEscalateContradictions } from "../src/mnemopi/settings";
import { getMnemopiSessionState } from "../src/mnemopi/state";
import memoryExtractionPrompt from "../src/prompts/system/memory-extraction-system.md" with { type: "text" };
import { AgentSession } from "../src/session/agent-session";
import type { AuthStorage } from "../src/session/auth-storage";
import { SessionManager } from "../src/session/session-manager";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";

describe("resolveMemoryCompletionInput", () => {
	it("splits an extraction call into instruction and input turns", () => {
		const rendered = "whatever Mnemopi rendered for the prompt slot";
		const request = resolveMemoryCompletionInput(rendered, {
			task: { kind: "memory-extraction", input: "Sam works at Globex." },
		});
		expect(request.systemPrompt).toBe(memoryExtractionPrompt);
		expect(request.prompt).toBe("Sam works at Globex.");
		// The rendered prompt is deliberately discarded: instructions belong in the
		// system turn and the user turn must carry only the text to extract from.
		expect(request.prompt).not.toContain("rendered");
	});

	it("keeps the rendered prompt and adds no system turn without an extraction task", () => {
		// Consolidation reaches the same completion fn with no task, so it must keep
		// the prompt Mnemopi rendered from consolidationPrompt.
		const rendered = "Summarize these memories faithfully.";
		expect(resolveMemoryCompletionInput(rendered)).toEqual({ prompt: rendered });
		expect(resolveMemoryCompletionInput(rendered, {})).toEqual({ prompt: rendered });
		expect(resolveMemoryCompletionInput(rendered, { maxTokens: 256 })).toEqual({ prompt: rendered });
	});
});

describe("managed Mnemopi contradiction review", () => {
	let dir: TempDir;
	let auth: AuthStorage;
	let session: AgentSession;
	let server: Bun.Server<undefined>;
	const requests: Array<{ model: string; reasoning_effort?: string; max_tokens?: number }> = [];

	beforeEach(() => {
		dir = TempDir.createSync("@memory-review-");
		auth = createInMemoryAuthStorage();
		requests.length = 0;
		server = Bun.serve({
			hostname: "127.0.0.1",
			port: 0,
			async fetch(request) {
				const body = (await request.json()) as (typeof requests)[number];
				requests.push(body);
				if (body.model === "rejected") {
					return Response.json({ error: { message: "Invalid request" } }, { status: 400 });
				}
				const chunks = [
					{ choices: [{ index: 0, delta: { role: "assistant", content: "ok" } }] },
					{ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
				];
				const stream = chunks.map(chunk => `data: ${JSON.stringify(chunk)}\n\n`).join("");
				return new Response(`${stream}data: [DONE]\n\n`, {
					headers: { "Content-Type": "text/event-stream" },
				});
			},
		});
	});

	afterEach(async () => {
		await session?.dispose();
		server.stop(true);
		auth.close();
		await dir.remove();
	});

	async function start(memory: string, slow?: string, overrides: Record<string, unknown> = {}) {
		const settings = Settings.isolated({
			"memory.backend": "mnemopi",
			"mnemopi.scoping": "global",
			"mnemopi.dbPath": dir.join("bank.db"),
			"mnemopi.noEmbeddings": true,
			"mnemopi.embeddingApiUrl": server.url.origin,
			"mnemopi.autoRetain": false,
			"mnemopi.llmMode": "smol",
			modelRoles: { memory, ...(slow ? { slow } : {}) },
			"retry.fallbackChains": { memory: [], slow: ["vault/plain"] },
			...overrides,
		});
		const modelRegistry = new ModelRegistry(auth, undefined, { ignoreLocalModelConfig: true });
		for (const provider of ["vault", "alternate"]) {
			modelRegistry.registerProvider(provider, {
				api: "openai-completions",
				baseUrl: `${server.url.origin}/v1`,
				apiKey: "test-key",
				compat: { supportsReasoningEffort: true, maxTokensField: "max_tokens" },
				models: ["plain", "rejected", "analyst", "elsewhere", "on-device"].map(id => ({
					id,
					name: id,
					...(id === "on-device" ? { api: "local-inference" as const, kind: "tiny" as const } : {}),
					baseUrl: id === "elsewhere" ? `${server.url.origin}/other` : undefined,
					reasoning: id === "analyst",
					thinking: id === "analyst" ? { mode: "effort", efforts: [Effort.Low, Effort.Medium] } : undefined,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 8192,
					maxTokens: 512,
				})),
			});
		}
		session = new AgentSession({
			agent: new Agent({ initialState: { model: modelRegistry.find("alternate", "plain"), tools: [] } }),
			sessionManager: SessionManager.inMemory(dir.path()),
			settings,
			modelRegistry,
		});
		await mnemopiBackend.start({ session, settings, modelRegistry, agentDir: dir.path(), taskDepth: 0 });
		const state = getMnemopiSessionState(session);
		if (!state) throw new Error("Mnemopi failed to start");
		return state.memory.runtimeOptions?.llm;
	}

	it("bills the selected slow role once, clamping its reasoning and output limits", async () => {
		const llm = await start("vault/plain", "vault/analyst:high");
		const opts = { signal: new AbortController().signal, maxTokens: 1024 };
		expect(await llm?.complete?.("first", opts)).toBe("ok");
		expect(await llm?.review?.("second", opts)).toBe("ok");
		expect(await llm?.review?.("duplicate", opts)).toBeNull();
		expect(requests).toMatchObject([
			{ model: "plain" },
			{ model: "analyst", reasoning_effort: "medium", max_tokens: 512 },
		]);
		expect(session.sessionManager.getBranch().filter(entry => entry.type === "model_usage")).toMatchObject([
			{ model: "plain", role: "memory", purpose: "memory" },
			{ model: "analyst", role: "slow", purpose: "memory" },
		]);
	});

	it("raises effort in place when SLOW is elsewhere, stopping at the model's ceiling", async () => {
		const llm = await start("vault/analyst:low", "alternate/analyst");
		const first = { signal: new AbortController().signal };
		const second = { signal: new AbortController().signal };
		expect(await llm?.complete?.("first", first)).toBe("ok");
		expect(await llm?.review?.("check", first)).toBe("ok");
		session.settings.overrideModelRoles({ memory: "vault/analyst:medium" });
		expect(await llm?.complete?.("second", second)).toBe("ok");
		expect(await llm?.review?.("duplicate", second)).toBeNull();
		expect(requests.map(request => request.reasoning_effort)).toEqual(["low", "medium", "medium"]);
	});

	it("pins overlapping reviews to their own successful fallback, not the first or latest route", async () => {
		const llm = await start("vault/rejected", "vault/analyst", {
			"retry.fallbackChains": { memory: ["alternate/plain"] },
		});
		const fallback = { signal: new AbortController().signal };
		const primary = { signal: new AbortController().signal };
		expect(await llm?.complete?.("first", fallback)).toBe("ok");
		session.settings.overrideModelRoles({ memory: "vault/plain", slow: "vault/analyst" });
		expect(await llm?.complete?.("second", primary)).toBe("ok");
		expect(await llm?.review?.("private to alternate", fallback)).toBeNull();
		expect(await llm?.review?.("private to vault", primary)).toBe("ok");
		expect(requests.map(request => request.model)).toEqual(["rejected", "plain", "plain", "analyst"]);
	});

	it("never switches endpoints, bypasses the allowlist, or tries the slow fallback chain", async () => {
		const llm = await start("vault/plain", "vault/elsewhere", {
			enabledModels: ["vault/plain", "vault/elsewhere", "vault/rejected"],
		});
		for (const slow of ["vault/elsewhere", "vault/analyst", "vault/rejected"]) {
			session.settings.overrideModelRoles({ memory: "vault/plain", slow });
			const opts = { signal: new AbortController().signal };
			expect(await llm?.complete?.("first", opts)).toBe("ok");
			expect(await llm?.review?.("check", opts)).toBeNull();
		}
		expect(requests.map(request => request.model)).toEqual(["plain", "plain", "plain", "rejected"]);
	});

	it("honors cancellation, offline policy, and a revoked opt-in between passes", async () => {
		const llm = await start("vault/plain", "vault/analyst");
		const controller = new AbortController();
		const canceled = { signal: controller.signal };
		const offline = { signal: new AbortController().signal };
		const disabled = { signal: new AbortController().signal };
		for (const opts of [canceled, offline, disabled]) expect(await llm?.complete?.("first", opts)).toBe("ok");
		controller.abort();
		expect(await llm?.review?.("canceled", canceled)).toBeNull();
		cfgOffline.override(session.settings, true);
		expect(await llm?.review?.("offline", offline)).toBeNull();
		cfgOffline.override(session.settings, false);
		cfgMnemopiEscalateContradictions.override(session.settings, false);
		expect(await llm?.review?.("disabled", disabled)).toBeNull();
		expect(requests.map(request => request.model)).toEqual(["plain", "plain", "plain"]);
	});

	it("keeps an on-device memory role local even with a remote slow model on the same provider", async () => {
		const llm = await start("vault/on-device", "vault/analyst");
		expect(llm?.complete).toBeFunction();
		expect(llm?.review).toBeUndefined();
		expect(requests).toHaveLength(0);
	});

	for (const overrides of [
		{ "mnemopi.llmMode": "none" },
		{ "mnemopi.llmMode": "remote", "mnemopi.llmBaseUrl": "https://example.invalid" },
		{ "mnemopi.contradictionMode": "off" },
		{ "mnemopi.escalateContradictions": false },
	]) {
		it(`does not install review for ${JSON.stringify(overrides)}`, async () => {
			const llm = await start("vault/plain", "vault/analyst", overrides);
			expect(llm?.review).toBeUndefined();
			expect(requests).toHaveLength(0);
		});
	}
});
