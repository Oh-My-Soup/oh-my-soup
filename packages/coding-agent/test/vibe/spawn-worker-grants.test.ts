/**
 * Contract: a vibe worker is a full coding agent the director can place on a
 * model of its choosing.
 *
 * - Tools: the director runs on a narrowed `read` + `vibe_*` set; the worker's
 *   spawn grants come from the pre-vibe snapshot and never carry `vibe_*`.
 * - Model: `vibe_spawn`'s `model` outranks the cli tier's model, under the same
 *   `task.perCallModel` gate as a `task` call's per-call model.
 */
import { afterEach, describe, expect, it, vi } from "bun:test";
import { AsyncJobManager } from "@oh-my-soup/pi-coding-agent/async/job-manager";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { AgentRegistry } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import type { ExecutorOptions } from "@oh-my-soup/pi-coding-agent/task/executor";
import * as executorModule from "@oh-my-soup/pi-coding-agent/task/executor";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { VIBE_TOOL_NAMES } from "@oh-my-soup/pi-coding-agent/tools/vibe";
import type { SingleResult } from "@oh-my-soup/pi-tui/tools/task";
import { VibeSessionRegistry } from "@oh-my-soup/pi-coding-agent/vibe/runtime";

const DIRECTOR_TOOLS = ["read", "todo", ...VIBE_TOOL_NAMES];

function makeParentSession(settings: Settings, extra: Partial<ToolSession> = {}): ToolSession {
	return {
		cwd: "/tmp",
		settings,
		asyncJobManager: new AsyncJobManager({ onJobComplete: () => {} }),
		getSessionId: () => "parent-session",
		getSessionFile: () => null,
		getArtifactsDir: () => null,
		taskDepth: 0,
		enableLsp: false,
		getEnabledToolNames: () => DIRECTOR_TOOLS,
		...extra,
	} as unknown as ToolSession;
}

async function spawnAndCaptureOptions(session: ToolSession, model?: string | string[]): Promise<ExecutorOptions> {
	const captured = Promise.withResolvers<ExecutorOptions>();
	vi.spyOn(executorModule, "runSubprocess").mockImplementation(async options => {
		captured.resolve(options);
		return {
			index: 0,
			id: options.id,
			agent: options.agent.name,
			agentSource: "bundled",
			task: options.task,
			exitCode: 0,
			output: "done",
			stderr: "",
			truncated: false,
			durationMs: 1,
			tokens: 0,
			requests: 0,
		} as SingleResult;
	});
	await VibeSessionRegistry.global().spawn(session, { cli: "good", prompt: "work", model });
	return captured.promise;
}

describe("vibe worker spawn grants", () => {
	afterEach(() => {
		vi.restoreAllMocks();
		VibeSessionRegistry.resetGlobalForTests();
		AgentRegistry.resetGlobalForTests();
	});

	it("spawns workers with the pre-vibe toolset instead of the director's vibe set", async () => {
		const options = await spawnAndCaptureOptions(
			makeParentSession(Settings.isolated(), {
				getVibeWorkerToolNames: () => ["read", "edit", "bash", "grep"],
			}),
		);

		expect(options.toolNames?.toSorted()).toEqual(["bash", "edit", "grep", "read"]);
	});

	it("sends grant provenance so workers can skip built-ins their runtime cannot host", async () => {
		// Regression: without sources, a headless `ask` or disabled `lsp` grant
		// read as an unknown capability and every worker died on turn 1.
		const options = await spawnAndCaptureOptions(
			makeParentSession(Settings.isolated(), {
				getVibeWorkerToolNames: () => ["read", "ask", "lsp"],
				getToolSources: () => ({
					read: "builtin\0read",
					ask: "builtin\0ask",
					lsp: "builtin\0lsp",
					vibe_spawn: "builtin\0vibe_spawn",
				}),
			}),
		);

		expect(options.toolSources).toEqual({ read: "builtin\0read", ask: "builtin\0ask", lsp: "builtin\0lsp" });
	});

	it("strips vibe tools even when the session exposes only its live grants", async () => {
		const options = await spawnAndCaptureOptions(makeParentSession(Settings.isolated()));

		expect(options.toolNames?.toSorted()).toEqual(["read", "todo"]);
	});

	it("lets the director's model outrank the cli tier's model", async () => {
		const options = await spawnAndCaptureOptions(
			makeParentSession(Settings.isolated({ modelRoles: { default: "anthropic/opus", task: "anthropic/sonnet" } })),
			"openai-codex/sol",
		);

		expect(options.modelOverride).toEqual(["openai-codex/sol"]);
		expect(options.modelRole).toBeUndefined();
	});

	it("refuses a director-chosen model when task.perCallModel is off", async () => {
		const spawn = VibeSessionRegistry.global().spawn(
			makeParentSession(Settings.isolated({ "task.perCallModel": "off" })),
			{ cli: "good", prompt: "work", model: "openai-codex/sol" },
		);

		await expect(spawn).rejects.toThrow(/Per-call model is disabled/);
	});

	it("refuses to let a strict-mode director override the operator's pinned worker model", async () => {
		const runSubprocess = vi.spyOn(executorModule, "runSubprocess");
		const spawn = VibeSessionRegistry.global().spawn(
			makeParentSession(
				Settings.isolated({
					"task.perCallModelStrict": true,
					"task.agentModelOverrides": { task: "anthropic/sonnet" },
				}),
			),
			{ cli: "good", prompt: "work", model: "openai-codex/sol" },
		);

		await expect(spawn).rejects.toThrow(/conflicts with task.agentModelOverrides/);
		expect(runSubprocess).not.toHaveBeenCalled();
	});
});
