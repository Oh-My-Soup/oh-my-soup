import { afterEach, describe, expect, it, vi } from "bun:test";
import type { AssistantMessage } from "@oh-my-soup/pi-ai";
import type { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import {
	cfgLspDiagnosticsOnEdit,
	cfgLspDiagnosticsOnWrite,
	cfgLspFormatOnWrite,
} from "@oh-my-soup/pi-coding-agent/lsp/settings";
import type { PlanModeState } from "@oh-my-soup/pi-coding-agent/plan-mode/state";
import type { AgentSession, PromptOptions } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { TaskTool } from "@oh-my-soup/pi-coding-agent/task";
import type { TaskParams } from "@oh-my-soup/pi-coding-agent/task/task-details";
import type { IsolationHandle, WorktreeBaseline } from "@oh-my-soup/pi-coding-agent/task/worktree";
import * as worktreeModule from "@oh-my-soup/pi-coding-agent/task/worktree";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { TempDir } from "@oh-my-soup/pi-utils";
import "@oh-my-soup/pi-coding-agent/tools/yield";
import {
	assistantStop,
	childSessionDefaults,
	mockCreateAgentSession,
	mockDiscovery,
	sessionEvents,
	testAgent,
	yieldEnd,
} from "../helpers/Ucodingagen10";

const TEST_TASK: TaskParams = { agent: "task", name: "CheckLsp", task: "Inspect LSP tools." };

function createYieldingSession(): AgentSession {
	const { emit, subscribe } = sessionEvents();
	const state = { messages: [] as AssistantMessage[] };

	return {
		...childSessionDefaults(["yield"]),
		state,
		subscribe,
		prompt: async (_text: string, _options?: PromptOptions) => {
			state.messages.push(assistantStop("done"));
			emit(yieldEnd({ ok: true }, "yield-call"));
			return true;
		},
		getLastAssistantMessage: () => state.messages[state.messages.length - 1],
	} as unknown as AgentSession;
}

function createSession(
	options: {
		isolationEnabled?: boolean;
		parentEnableLsp?: boolean;
		planMode?: PlanModeState;
		sessionFile?: string | null;
		taskEnableLsp?: boolean;
	} = {},
): ToolSession {
	const modelRegistry = {
		authStorage: undefined,
		refresh: async () => {},
		getAvailable: () => [],
		getApiKey: async () => null,
	} as unknown as ModelRegistry;

	return {
		cwd: "/tmp",
		hasUI: false,
		enableLsp: options.parentEnableLsp,
		settings: Settings.isolated({
			"task.isolation.enabled": options.isolationEnabled ?? false,
			"isolation.backend": "rcopy",
			...(options.taskEnableLsp !== undefined ? { "task.enableLsp": options.taskEnableLsp } : {}),
		}),
		getSessionFile: () => options.sessionFile ?? null,
		getSessionSpawns: () => "*",
		getEnabledToolNames: () => [
			"lsp",
			"read",
			"grep",
			"glob",
			"web_search",
			"ast_grep",
			"bash",
			"memory_edit",
			"retain",
			"todo",
		],
		modelRegistry,
		getPlanModeState: () => options.planMode,
	} as unknown as ToolSession;
}

function mockIsolation(): void {
	const baseline: WorktreeBaseline = {
		root: {
			repoRoot: "/repo",
			headCommit: "HEAD",
			staged: "",
			unstaged: "",
			untracked: [],
			untrackedPatch: "",
		},
		nested: [],
	};
	const isolationHandle: IsolationHandle = {
		mergedDir: "/tmp/isolated-subagent",
		backend: worktreeModule.parseIsolationBackend("rcopy")!,
		fellBack: false,
		fallbackReason: null,
	};

	vi.spyOn(worktreeModule, "getRepoRoot").mockResolvedValue("/repo");
	vi.spyOn(worktreeModule, "captureBaseline").mockResolvedValue(baseline);
	vi.spyOn(worktreeModule, "ensureIsolation").mockResolvedValue(isolationHandle);
	vi.spyOn(worktreeModule, "captureDeltaPatch").mockResolvedValue({ rootPatch: "", nestedPatches: [] });
	vi.spyOn(worktreeModule, "cleanupIsolation").mockResolvedValue();
}

describe("subagent LSP availability", () => {
	afterEach(() => vi.restoreAllMocks());

	async function dispatch(session: ToolSession, tools: string[], isolated = false) {
		mockDiscovery([{ ...testAgent(), tools }]);
		const opened = mockCreateAgentSession(createYieldingSession());
		const tool = await TaskTool.create(session);
		await tool.execute("tool-call", isolated ? { ...TEST_TASK, isolated } : TEST_TASK);
		const options = opened.mock.calls[0]?.[0];
		if (!options) throw new Error("Expected a child session");
		return options;
	}

	it.each([
		{ label: "default", lsp: true, checks: false },
		{ label: "task opt-in", taskEnableLsp: true, lsp: true, checks: true },
		{ label: "parent opt-out", parentEnableLsp: false, taskEnableLsp: true, lsp: false },
	])("applies LSP policy for $label", async ({ lsp, checks, ...config }) => {
		const options = await dispatch(createSession(config), ["lsp", "edit", "write"]);
		expect(options.enableLsp).toBe(lsp);
		if (lsp) expect(options.toolNames).toContain("lsp");
		if (checks === undefined) return;
		const { settings } = options;
		if (!settings) throw new Error("Expected child LSP settings");
		expect(cfgLspDiagnosticsOnWrite.get(settings)).toBe(checks);
		if (checks === false) {
			expect(cfgLspFormatOnWrite.get(settings)).toBe(false);
			expect(cfgLspDiagnosticsOnEdit.get(settings)).toBe(false);
		}
	});

	it("keeps LSP available and persists the worktree cwd for an isolated child", async () => {
		mockIsolation();
		await using dir = await TempDir.create("oms-isolated-session-cwd-");
		const session = createSession({ isolationEnabled: true, sessionFile: dir.join("parent.jsonl") });
		const options = await dispatch(session, ["lsp", "write"], true);
		expect(options).toMatchObject({ cwd: "/tmp/isolated-subagent", enableLsp: true });
		expect(options.sessionManager?.getCwd()).toBe("/tmp/isolated-subagent");
	});

	it("clamps plan-mode mixed-capability tools despite ordinary settings", async () => {
		const planMode = { enabled: true, planFilePath: "local://PLAN.md" };
		const options = await dispatch(createSession({ planMode, taskEnableLsp: true }), [
			"bash",
			"ast_grep",
			"memory_edit",
			"retain",
			"todo",
		]);
		expect(options).toMatchObject({ enableLsp: false, enableIrc: false, restrictToolNames: true });
		// The child's tools are the parent's enabled set clamped to plan mode's read-only list.
		for (const name of ["read", "grep", "glob", "web_search", "ast_grep"]) expect(options.toolNames).toContain(name);
		for (const name of ["lsp", "bash", "memory_edit", "retain", "todo"])
			expect(options.toolNames).not.toContain(name);
	});
});
