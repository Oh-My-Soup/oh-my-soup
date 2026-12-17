/**
 * A session's Mnemopi backend starts in the background so session creation stays fast, but its
 * first prompt must not overtake that start: with `mnemopi.autoRecall` on, the first request carries
 * the recalled memories, and a `recall` during that turn finds an initialised backend. `oms -p` and
 * RPC clients prompt the moment the session exists (#22729).
 */
import { afterEach, describe, expect, it, vi } from "bun:test";
import { createMockModel } from "@oh-my-soup/pi-ai/providers/mock";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { mnemopiBackend } from "@oh-my-soup/pi-coding-agent/mnemopi/backend";
import { getMnemopiSessionState } from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import { AgentLifecycleManager } from "@oh-my-soup/pi-coding-agent/registry/agent-lifecycle";
import { AgentRegistry } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import * as sdk from "@oh-my-soup/pi-coding-agent/sdk";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import * as settingsStream from "@oh-my-soup/pi-coding-agent/session/settings-stream-fn";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";
import { LEAN_STARTUP } from "./helpers/sdk-lean-session";

const model = getBundledModel("muse-code", "muse-spark-1.3-contributor");
const MEMORY = "Production deployments of the web service require approval from the release captain.";

afterEach(() => {
	vi.restoreAllMocks();
	AgentLifecycleManager.resetGlobalForTests();
	AgentRegistry.resetGlobalForTests();
});

describe("Mnemopi startup and a session's first prompt", () => {
	it("recalls stored memories into the first request of a session prompted right after creation", async () => {
		using dir = TempDir.createSync("mnemopi-first-prompt-");
		const auth = createInMemoryAuthStorage();
		auth.keys.setRuntime("muse-code", "test-key");
		const systemPrompts: string[] = [];
		const mock = createMockModel({ handler: { content: [{ type: "text", text: "ok" }] } });
		const realStreamFactory = settingsStream.createSettingsAwareStreamFn;
		vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Network is disabled in this test"));
		vi.spyOn(settingsStream, "createSettingsAwareStreamFn").mockImplementation((settings, _base, slow) =>
			realStreamFactory(
				settings,
				(streamModel, context, options) => {
					// A model without a native instruction channel gets the prompt as a synthetic first user turn.
					const [opener] = context.messages;
					const relocated =
						opener?.role === "user" && opener.synthetic && typeof opener.content === "string"
							? [opener.content]
							: [];
					systemPrompts.push((context.systemPrompt ?? relocated).join("\n"));
					return mock.stream(streamModel, context, options);
				},
				slow,
			),
		);
		const started = Promise.withResolvers<void>();
		const realStart = mnemopiBackend.start;
		vi.spyOn(mnemopiBackend, "start").mockImplementation(async options => {
			await realStart.call(mnemopiBackend, options);
			started.resolve();
		});
		const settings = Settings.isolated({
			"marketplace.autoUpdate": "off",
			"compaction.enabled": false,
			"task.enableLsp": false,
			"autolearn.enabled": false,
			"memory.backend": "mnemopi",
			"mnemopi.scoping": "global",
			"mnemopi.dbPath": dir.join("mnemopi.db"),
			"mnemopi.noEmbeddings": true,
			"mnemopi.llmMode": "none",
			"mnemopi.recallRelevance": "off",
			"mnemopi.autoRecall": true,
			"mnemopi.autoRetain": false,
		});
		const open = async (name: string) =>
			(
				await sdk.createAgentSession({
					cwd: dir.path(),
					agentDir: dir.path(),
					authStorage: auth,
					model,
					settings,
					sessionManager: SessionManager.create(dir.path(), dir.join(name)),
					toolNames: [],
					...LEAN_STARTUP,
					rules: [],
				})
			).session;
		try {
			// An earlier process stored the memory.
			const seeding = await open("seed");
			await started.promise;
			await getMnemopiSessionState(seeding)!.rememberScoped(MEMORY);
			await seeding.dispose();

			// A fresh process prompts as soon as its session exists, as `oms -p` and RPC do.
			const session = await open("fresh");
			try {
				await session.prompt("What approval is required to deploy the production web service?");
			} finally {
				await session.dispose();
			}
			expect(systemPrompts).toHaveLength(1);
			expect(systemPrompts[0]).toContain("release captain");
		} finally {
			auth.close();
		}
	}, 60_000);
});
