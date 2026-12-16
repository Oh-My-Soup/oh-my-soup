import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as path from "node:path";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { captureDelegatedChanges, rewardOwner } from "@oh-my-soup/pi-coding-agent/mnemopi/delegated-change";
import { AgentRegistry } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import { createAgentSession } from "@oh-my-soup/pi-coding-agent/sdk";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import type { AuthStorage } from "@oh-my-soup/pi-coding-agent/session/auth-storage";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import type { FileChangeReport, ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";

let root: TempDir;
let authStorage: AuthStorage;
let modelRegistry: ModelRegistry;
let settings: Settings;
const sessions: AgentSession[] = [];

beforeEach(() => {
	root = TempDir.createSync("@oms-delegated-change-");
	authStorage = createInMemoryAuthStorage();
	modelRegistry = new ModelRegistry(authStorage, undefined, { ignoreLocalModelConfig: true });
	settings = Settings.isolated({
		"async.enabled": false,
		"autolearn.enabled": true,
		"memory.backend": "mnemopi",
		"mnemopi.scoping": "global",
		"mnemopi.dbPath": root.join("bank.db"),
		"mnemopi.noEmbeddings": true,
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.contradictionMode": "off",
	});
});

afterEach(async () => {
	for (const session of sessions.splice(0).reverse()) await session.dispose();
	authStorage.close();
	await root.remove();
});

async function start(parent?: ToolSession, cwd = root.path()) {
	const { session } = await createAgentSession({
		cwd,
		agentDir: root.path(),
		settings,
		modelRegistry,
		authStorage,
		model: getBundledModel("openai", "gpt-4o-mini"),
		sessionManager: SessionManager.inMemory(cwd),
		agentRegistry: new AgentRegistry(),
		bindProcessState: false,
		disableExtensionDiscovery: true,
		skills: [],
		contextFiles: [],
		promptTemplates: [],
		slashCommands: [],
		enableMCP: false,
		enableLsp: false,
		skipPythonPreflight: true,
		toolNames: ["read", "write"],
		parentMnemopiSessionState: parent?.getMnemopiSessionState?.(),
		taskDepth: parent ? (parent.taskDepth ?? 0) + 1 : 0,
		agentId: parent ? "Worker" : undefined,
		parentAgentId: parent?.getAgentId?.() ?? undefined,
		onDelegatedChange: parent ? captureDelegatedChanges(parent, { isIsolated: parent.cwd !== cwd }) : undefined,
	});
	sessions.push(session);
	const tools: ToolSession = Reflect.get(session.getToolByName("read") ?? {}, "session");
	return tools;
}

const source = "export const value = 123;\n";
const revision = Bun.SHA256.hash(source, "hex");
const selection = Bun.SHA256.hash("suite", "hex");

describe("subagent reward evidence", () => {
	it("waits for the owner's check after a shared write, with no authority to settle in the child", async () => {
		const parent = await start();
		const owner = rewardOwner(parent)!;
		const child = await start(parent);
		await child.getToolByName!("write")!.execute("shared", { path: "shared.ts", content: source });
		expect(rewardOwner(child)).toBeUndefined();
		expect(owner.stats().outcomes).toBe(0);
		const actual = await Bun.file(root.join("shared.ts")).text();
		owner.begin("shared.ts", actual.replaceAll("\r\n", "\n"), revision, selection)!(false);
		expect(owner.stats()).toMatchObject({ outcomes: 1, successes: 0 });

		// Even with the same project, session id and database, the old channel can't follow a reset.
		parent.getMnemopiSessionState!()!.resetConversationTracking();
		const current = rewardOwner(parent)!;
		child.recordFileChange!({ path: root.join("late.ts"), tool: "edit", before: null, after: source });
		expect(current.begin("late.ts", source, revision, selection)).toBeUndefined();

		// The fresh channel accepts a new child, but a later deletion revokes the pending edit.
		const fresh = await start(parent);
		const file = root.join("removed.ts");
		fresh.recordFileChange!({ path: file, tool: "write", before: null, after: source });
		fresh.recordFileChange!({ path: file, tool: "edit", before: source, after: null });
		expect(current.begin("removed.ts", source, revision, selection)).toBeUndefined();
	}, 30_000);

	it("accepts only an isolated patch applied for the dispatching owner, never a checkout edit", async () => {
		const parent = await start();
		const owner = rewardOwner(parent)!;
		const report: FileChangeReport = {
			path: root.join("merged.ts"),
			tool: "task",
			agent: { agent: "Isolated", parent: parent.getAgentId?.() ?? undefined },
			before: null,
			after: source,
		};
		const checkout = root.join("checkout");
		await Bun.write(path.join(checkout, "merged.ts"), source);
		const isolated = await start(parent, checkout);
		isolated.recordFileChange!({
			path: path.join(checkout, "merged.ts"),
			tool: "write",
			before: null,
			after: source,
		});
		expect(owner.begin("checkout/merged.ts", source, revision, selection)).toBeUndefined();
		expect(owner.begin("merged.ts", source, revision, selection)).toBeUndefined();
		await Bun.write(report.path, source);
		parent.recordFileChange!(report, owner);
		expect(owner.stats().outcomes).toBe(0);
		owner.begin("merged.ts", source, revision, selection)!(true);
		expect(owner.stats()).toMatchObject({ outcomes: 1, successes: 1 });

		parent.getMnemopiSessionState!()!.resetConversationTracking();
		parent.recordFileChange!(report, owner);
		expect(rewardOwner(parent)!.begin("merged.ts", source, revision, selection)).toBeUndefined();
	}, 30_000);
});
