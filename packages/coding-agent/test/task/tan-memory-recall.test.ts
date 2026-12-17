/**
 * `/tan` inherits the parent's conversation for context, not as new memory.
 * The clone sends the parent's request prefix and recalled memory unchanged (providers may
 * project recalled system blocks into a user message, so the actual request text is compared)
 * and retains only the work added to its own transcript.
 */
import { afterEach, expect, it, vi } from "bun:test";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { hindsightBackend } from "@oh-my-soup/pi-coding-agent/hindsight/backend";
import { mnemopiBackend } from "@oh-my-soup/pi-coding-agent/mnemopi/backend";
import { getMnemopiSessionState } from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import { AgentLifecycleManager } from "@oh-my-soup/pi-coding-agent/registry/agent-lifecycle";
import { AgentRegistry } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import * as sdk from "@oh-my-soup/pi-coding-agent/sdk";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { AuthStorage } from "@oh-my-soup/pi-coding-agent/session/auth-storage";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import { TempDir } from "@oh-my-soup/pi-utils";
import { mockSessionStream, openMockSession, runTanJob } from "../helpers/Ucodingagen10";

const MEMORY = "The deploy host is alpha-7.";

afterEach(() => {
	vi.restoreAllMocks();
	AgentLifecycleManager.resetGlobalForTests();
	AgentRegistry.resetGlobalForTests();
});

function createParent(dir: TempDir, auth: AuthStorage, settings: Settings) {
	return openMockSession(dir, auth, {
		settings,
		sessionManager: SessionManager.create(dir.path(), dir.join("parent")),
	});
}

async function runTan(parent: AgentSession, work: string, onClone: () => Promise<void>) {
	const realCreate = sdk.createAgentSession;
	vi.spyOn(sdk, "createAgentSession").mockImplementation(async options => {
		const created = await realCreate(options);
		await onClone();
		return created;
	});
	await runTanJob(parent, work);
}

/** The text parts of `messages` that carry the recalled memory. */
function memoryTexts(messages: ReadonlyArray<{ content: unknown }>): string[] {
	return messages
		.flatMap(message =>
			typeof message.content === "string"
				? [message.content]
				: Array.isArray(message.content)
					? message.content.flatMap((part: { type?: string; text?: string }) =>
							part.type === "text" && part.text !== undefined ? [part.text] : [],
						)
					: [],
		)
		.filter(text => text.includes(MEMORY));
}

it("preserves the parent's request prefix and recalled memory in a /tan clone", async () => {
	using dir = TempDir.createSync("oms-tan-memory-recall-");
	const auth = await AuthStorage.create(dir.join("auth.db"));
	auth.keys.setRuntime("muse-code", "test-key");
	const systemPrompts: string[][] = [];
	const memoryBlocks: string[][] = [];
	vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Network is disabled in this test"));
	mockSessionStream("alpha-7", (_model, context) => {
		systemPrompts.push([...(context.systemPrompt ?? [])]);
		memoryBlocks.push(memoryTexts(context.messages));
	});
	// Sessions start Mnemopi in the background: [parent, clone] settle as each start finishes.
	const mnemopiStarts = [Promise.withResolvers<void>(), Promise.withResolvers<void>()];
	const realStart = mnemopiBackend.start;
	const pendingStarts = [...mnemopiStarts];
	vi.spyOn(mnemopiBackend, "start").mockImplementation(async options => {
		await realStart.call(mnemopiBackend, options);
		pendingStarts.shift()?.resolve();
	});
	const settings = Settings.isolated({
		"marketplace.autoUpdate": "off",
		"compaction.enabled": false,
		"task.enableLsp": false,
		"memory.backend": "mnemopi",
		"mnemopi.scoping": "global",
		"mnemopi.dbPath": dir.join("mnemopi.db"),
		"mnemopi.noEmbeddings": true,
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.recallRelevance": "off",
	});
	try {
		const parent = await createParent(dir, auth, settings);
		try {
			await mnemopiStarts[0]!.promise;
			await getMnemopiSessionState(parent)!.rememberScoped(MEMORY);
			await parent.prompt("Where is the deploy host?");
			const parentPrompt = systemPrompts.at(-1)!;
			const parentMemory = memoryBlocks.at(-1)!;
			// The recall reaches the request exactly once, in whichever block the provider projects it to.
			expect([...parentPrompt, ...parentMemory].join("\n").split(MEMORY)).toHaveLength(2);

			const requestsBeforeClone = systemPrompts.length;
			await runTan(parent, "Check the deploy host", () => mnemopiStarts[1]!.promise);
			const clonePrompt = systemPrompts[requestsBeforeClone];
			expect(clonePrompt).toEqual(parentPrompt);
			expect(memoryBlocks[requestsBeforeClone]).toEqual(parentMemory);
		} finally {
			await parent.dispose();
		}
	} finally {
		auth.close();
	}
});

it("retains only new /tan turns in a separate Hindsight document", async () => {
	using dir = TempDir.createSync("oms-tan-hindsight-retain-");
	const auth = await AuthStorage.create(dir.join("auth.db"));
	auth.keys.setRuntime("muse-code", "test-key");
	const apiUrl = "http://hindsight.test";
	const documents = new Map<string, string>();
	const parentRetained = Promise.withResolvers<void>();
	const forkRetained = Promise.withResolvers<void>();
	const captureRetain = async (input: string | URL | Request, init?: RequestInit | BunFetchRequestInit) => {
		const url = String(input);
		if (!url.startsWith(`${apiUrl}/`)) throw new Error(`Unexpected request: ${url}`);
		if (url.endsWith("/memories") && init?.method === "POST") {
			const { items }: { items: { document_id: string; content: string }[] } = JSON.parse(String(init.body));
			for (const item of items) {
				documents.set(item.document_id, item.content);
				(item.document_id.includes(":tan:") ? forkRetained : parentRetained).resolve();
			}
		}
		return Response.json({});
	};
	const fetchMock = Object.assign(captureRetain, { preconnect: globalThis.fetch.preconnect });
	vi.spyOn(globalThis, "fetch").mockImplementation(fetchMock);
	let reply = "The parent deploy host is alpha-7.";
	mockSessionStream(() => reply);
	const parentStarted = Promise.withResolvers<void>();
	const cloneStarted = Promise.withResolvers<void>();
	const realStart = hindsightBackend.start;
	vi.spyOn(hindsightBackend, "start").mockImplementation(async options => {
		await realStart.call(hindsightBackend, options);
		(options.session.sessionId.includes(":tan:") ? cloneStarted : parentStarted).resolve();
	});
	const settings = Settings.isolated({
		"marketplace.autoUpdate": "off",
		"compaction.enabled": false,
		"task.enableLsp": false,
		"memory.backend": "hindsight",
		"hindsight.apiUrl": apiUrl,
		"hindsight.autoRecall": false,
		"hindsight.mentalModelsEnabled": false,
		"hindsight.retainEveryNTurns": 1,
	});
	try {
		const parent = await createParent(dir, auth, settings);
		try {
			await parentStarted.promise;
			await parent.prompt("Parent transcript: the deploy host is alpha-7.");
			await parentRetained.promise;
			const parentDocument = documents.get(parent.sessionId);
			expect(parentDocument).toContain("the deploy host is alpha-7");
			expect(parentDocument).toContain("The parent deploy host is alpha-7.");
			reply = "Staging deploys from beta-2.";

			await runTan(parent, "Tan transcript: inspect staging.", () => cloneStarted.promise);
			await forkRetained.promise;
			const forkDocument = [...documents].find(([id]) => id.startsWith(`${parent.sessionId}:tan:`))?.[1];
			expect(forkDocument).toContain("inspect staging");
			expect(forkDocument).toContain("Staging deploys from beta-2.");
			expect(forkDocument).not.toContain("the deploy host is alpha-7");
			expect(forkDocument).not.toContain("The parent deploy host is alpha-7.");
			expect(documents.get(parent.sessionId)).toBe(parentDocument);
		} finally {
			await parent.dispose();
		}
	} finally {
		auth.close();
	}
});
