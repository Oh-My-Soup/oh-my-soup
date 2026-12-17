import { afterAll, beforeAll, describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentToolContext } from "@oh-my-soup/pi-agent-core";
import { closeModelCache } from "@oh-my-soup/pi-catalog/model-cache";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { createAgentSession } from "@oh-my-soup/pi-coding-agent/sdk";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { AgentStorage } from "@oh-my-soup/pi-coding-agent/session/agent-storage";
import { AuthStorage } from "@oh-my-soup/pi-coding-agent/session/auth-storage";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import { removeSyncWithRetries, Snowflake } from "@oh-my-soup/pi-utils";
import { resultText } from "../helpers/Ucodingagen5";

const BASE_SETTINGS = {
	"bashInterceptor.enabled": false,
	"bash.patterns": [{ match: "rm -rf *", approval: "deny" }],
} as const;

function emptyWorkspaceTree(cwd: string) {
	return { rootPath: cwd, rendered: ".\n", truncated: false, totalLines: 1, agentsMdFiles: [] };
}

describe("tools.approvalMode setting", () => {
	let tempDir: string;
	let session: AgentSession;
	let authStorage: AuthStorage;

	beforeAll(async () => {
		tempDir = fs.mkdtempSync(path.join(os.tmpdir(), `pi-approval-mode-${Snowflake.next()}-`));
		const cwd = path.join(tempDir, "cwd");
		fs.mkdirSync(cwd, { recursive: true });
		const sessionManager = SessionManager.create(cwd, path.join(tempDir, "sessions"));
		authStorage = await AuthStorage.create(":memory:");
		const created = await createAgentSession({
			cwd,
			agentDir: tempDir,
			authStorage,
			sessionManager,
			settings: Settings.isolated(BASE_SETTINGS),
			model: getBundledModel("openai", "gpt-4o-mini"),
			disableExtensionDiscovery: true,
			skills: [],
			contextFiles: [],
			workspaceTree: emptyWorkspaceTree(cwd),
			promptTemplates: [],
			slashCommands: [],
			enableMCP: false,
			enableLsp: false,
			toolNames: ["bash"],
		});
		session = created.session;
	});

	afterAll(async () => {
		await session.dispose();
		authStorage.close();
		// The session opened `<agentDir>/agent.db` and `models.db`; Windows cannot delete open databases.
		AgentStorage.close();
		closeModelCache();
		removeSyncWithRetries(tempDir);
	});

	function run(command: string, settings?: Record<string, unknown> | null, override: object = {}) {
		const bash = session.getToolByName("bash");
		if (!bash) throw new Error("Expected bash tool");
		const args = { command };
		if (settings === undefined) return bash.execute("approval", args);
		const context =
			settings === null ? override : { settings: Settings.isolated({ ...BASE_SETTINGS, ...settings }), ...override };
		return bash.execute("approval", args, undefined, undefined, context as AgentToolContext);
	}

	const command = "echo allowed";
	const critical = "rm -f ./absent.txt";
	const denied = "rm -rf absent-dir";
	const ask = { "tools.approvalMode": "always-ask" };
	const write = { "tools.approvalMode": "write" };
	const allow = { "tools.approval": { bash: "allow" } };
	const prompt = { "tools.approval": { bash: "prompt" } };
	const deny = { "tools.approval": { bash: "deny" } };
	const auto = { autoApprove: true };
	const acp = (command: string) => ({ acpApprovedArgs: { command } });

	it.each([
		{ label: "yolo by default", settings: {} },
		{ label: "omitted context inherits session settings" },
		{ label: "explicit allow overrides always-ask", settings: { ...ask, ...allow } },
		{ label: "--auto-approve overrides always-ask", settings: ask, override: auto },
		{ label: "ACP approval satisfies an explicit prompt", settings: { ...ask, ...prompt }, override: acp(command) },
	])("executes a normal command when $label", async ({ settings, override }) => {
		expect(resultText(await run(command, settings, override))).toContain("allowed");
	});

	it.each([
		{ label: "yolo with bash allowed", settings: allow },
		{ label: "--auto-approve", settings: ask, override: auto },
		{ label: "ACP approval", settings: ask, override: acp(critical) },
	])("executes a critical-pattern command with $label", async ({ settings, override }) => {
		expect(resultText(await run(critical, settings, override))).toContain("(no output, exit code 0)");
	});

	it.each([
		["empty context", null],
		["always-ask", ask],
		["write mode", write],
		["explicit prompt in yolo", prompt],
	])("fails closed without a UI in %s", async (_, settings) => {
		await expect(run(command, settings)).rejects.toThrow(/requires approval but no interactive UI available/);
	});

	it("keeps explicit denies and attributes pattern denies to tool policy, even with ACP approval", async () => {
		await expect(run(command, { ...ask, ...deny })).rejects.toThrow(/blocked by user policy/);
		await expect(run(denied, allow)).rejects.toThrow(
			'Tool "bash" is blocked by tool policy.\nReason: Blocked by bash pattern: rm -rf *',
		);
		await expect(run(denied, ask, acp(denied))).rejects.toThrow(/blocked by tool policy/);
	});

	it("xd:// dispatch approval (xdevPolicyKey) suppresses the tier-only re-prompt", async () => {
		// The write tool's outer gate already prompted at the device tool's tier;
		// without the flag this exact call rejects (see the always-ask case above).
		expect(resultText(await run("echo dispatched", ask, { xdevPolicyKey: "bash" }))).toContain("dispatched");
	});

	it("xd:// dispatch approval does not cover explicit prompts under another key, or deny policies", async () => {
		// The outer gate resolved `tools.approval.<device>`; a policy keyed
		// elsewhere was never asked about, so it must still prompt.
		await expect(run("echo blocked", { ...ask, ...prompt }, { xdevPolicyKey: "other_device" })).rejects.toThrow(
			/requires approval but no interactive UI available/,
		);
		await expect(run("echo blocked", { ...ask, ...deny }, { xdevPolicyKey: "bash" })).rejects.toThrow(
			/blocked by user policy/,
		);
	});

	it("ACP approval still requires provider safety checks", async () => {
		await expect(
			run(command, ask, {
				...acp(command),
				toolCall: {
					batchId: "safety-batch",
					index: 0,
					total: 1,
					toolCalls: [],
					providerMetadata: {
						type: "computer",
						providerItemId: "computer-call",
						actions: [],
						pendingSafetyChecks: [{ id: "safety-check" }],
					},
				},
			}),
		).rejects.toThrow(/pending provider safety checks but no interactive UI/);
	});
});
