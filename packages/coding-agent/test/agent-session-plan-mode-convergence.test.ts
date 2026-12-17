/**
 * Contract: plan mode converges on `ask`/`propose` (or `write xd://propose`) however a turn ends: non-user producers (advisor, IRC) never
 * wake it, decision reminders are capped (PLAN_MODE_REMINDER_MAX) and reset by either decision tool, and leaving
 * it drops its read-only rules from model context, live and on restore.
 */
import { afterEach, describe, expect, it } from "bun:test";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, ToolApproval, ToolLoadMode } from "@oh-my-soup/pi-agent-core";
import { createMockModel, type MockCall, type MockResponse } from "@oh-my-soup/pi-ai/providers/mock";
import type { CustomTool } from "@oh-my-soup/pi-coding-agent/extensibility/custom-tools/types";
import { resolveLocalUrlToPath } from "@oh-my-soup/pi-coding-agent/internal-urls";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { convertToLlm, PLAN_MODE_CONTEXT_MESSAGE_TYPE } from "@oh-my-soup/pi-coding-agent/session/messages";
import planModeReminderPrompt from "../src/prompts/system/plan-mode-tool-decision-reminder.md" with { type: "text" };
import { createTestSession, disposeTestSessions, sonnet, type TestSession } from "./helpers/t-agent-session-7";

/** A literal (non-templated) line of the reminder prompt, so the test pins the reminder by its real content. */
const REMINDER_FRAGMENT = planModeReminderPrompt
	.split("\n")
	.map(line => line.trim())
	.find(line => line.length > 20 && !line.includes("{{"))!;
const CHROME = "mcp__chrome_devtools_list_pages";
const CONTEXT = "mcp__context_query_docs";

afterEach(disposeTestSessions);

function fakeTool(name: string) {
	return {
		name,
		label: name,
		description: `Fake ${name}`,
		parameters: type({}),
		execute: async () => ({ content: [{ type: "text" as const, text: "ok" }] }),
	};
}

function mcpTool(name: string, loadMode: ToolLoadMode, approval: ToolApproval = "read"): CustomTool {
	const server = name.slice("mcp__".length);
	return { ...fakeTool(name), loadMode, approval, mcpServerName: server, mcpToolName: server };
}

const say = (text: string): MockResponse => ({ content: [text] });
const call = (name: string, args = {}): MockResponse => ({ content: [{ type: "toolCall", name, arguments: args }] });
/** Planning text interleaved with non-decision tool calls: three turns that stop without deciding. */
const UNDECIDED = ["a", "b", "c"].flatMap(path => [say(path), call("read", { path })]);

interface PlanOptions {
	/** Run under PlanYolo, starting from `read` (plus `write`), optionally with `xd://` devices mounted. */
	yolo?: { write?: boolean; xdev?: boolean; deviceOnlyWrite?: boolean };
	rebuildGate?: { fail: boolean };
	advisorResponses?: MockResponse[];
}

const BUILT_INS = ["ask", "write", "read"];

/** A plan-mode session; turns past the scripted `responses` answer "planning". */
function createPlanSession(responses: MockResponse[] = [], { yolo, rebuildGate, advisorResponses }: PlanOptions = {}) {
	const xdev = yolo?.xdev ?? false;
	// The plan-submission tool leaves plan details on its result, so a submission is observable
	// as a convergence-counter reset, whether it arrives as `propose` or as `write xd://propose`.
	const details = { planFilePath: "local://test-reset-plan.md", title: "test-reset", planExists: true };
	const content = [{ type: "text" as const, text: "Plan ready for approval." }];
	const submit = async () => ({ content, details });
	const toolRegistry = new Map<string, AgentTool>(BUILT_INS.map(name => [name, fakeTool(name)]));
	toolRegistry.set("propose", { ...fakeTool("propose"), approval: "read", execute: submit });
	const write = fakeTool("write");
	toolRegistry.set("write", {
		...write,
		execute: async (_id: string, args: { path?: unknown } | undefined) =>
			args?.path === "xd://propose" ? submit() : write.execute(),
	} as AgentTool);
	// `propose` presents top-level while plan mode is on, and `write` carries the `xd://` device
	// transport, so a discoverable tool mounts only while it is active in the session.
	const base = yolo ? (yolo.write ? ["read", "write"] : ["read"]) : ["ask", "write", "read"];
	const initial = [...base, "propose"];
	let deviceOnlyWrite = yolo?.deviceOnlyWrite === true;
	let pendingFullWriteDescription = false;
	const advisorMock = advisorResponses ? createMockModel({ responses: advisorResponses }) : undefined;
	const harness: TestSession = createTestSession({
		mock: { responses, handler: say("planning") },
		tools: initial.map(name => toolRegistry.get(name)!),
		agent: { convertToLlm },
		config: {
			toolRegistry,
			builtInToolNames: BUILT_INS,
			advisorStreamFn: advisorMock?.stream,
			planYolo: yolo ? { target: sonnet() } : undefined,
			isDeviceOnlyWrite: () => deviceOnlyWrite,
			setDeviceOnlyWrite: enabled => {
				deviceOnlyWrite = enabled;
			},
			setPendingFullWriteDescription: enabled => {
				pendingFullWriteDescription = enabled;
			},
			xdev: xdev
				? {
						tools: toolRegistry,
						mountedNames: new Set<string>(),
						builtInNames: new Set(BUILT_INS),
						isActive: name => harness.session.agent.state.tools.some(tool => tool.name === name) ?? false,
					}
				: undefined,
			rebuildSystemPrompt: rebuildGate
				? async () => {
						if (rebuildGate.fail) throw new Error("rebuild failed");
						return { systemPrompt: ["Test"] };
					}
				: undefined,
		},
	});
	if (!yolo) harness.session.setPlanModeState({ enabled: true, planFilePath: "local://PLAN.md" });
	return {
		...harness,
		advisorMock,
		isDeviceOnlyWrite: () => deviceOnlyWrite,
		isPendingFullWriteDescription: () => pendingFullWriteDescription,
	};
}

async function run(session: AgentSession, text: string): Promise<void> {
	await session.prompt(text);
	await session.waitForIdle();
}

/** A PlanYolo session that has run its plan phase. */
async function plannedYolo(yolo: PlanOptions["yolo"] = {}, rebuildGate?: { fail: boolean }): Promise<AgentSession> {
	const { session } = createPlanSession([], { yolo, rebuildGate });
	await run(session, "make a plan");
	return session;
}

/** Writes `local://<name>-plan.md` and returns the live plan-proposal handler. */
async function planHandler(session: AgentSession, name: string) {
	await Bun.write(
		resolveLocalUrlToPath(`local://${name}-plan.md`, session.sessionManager),
		`# ${name} plan\n\nImplement it.\n`,
	);
	const handler = session.peekPlanProposalHandler();
	if (!handler) throw new Error("Expected a plan proposal handler");
	return handler;
}

async function approve(session: AgentSession, name: string) {
	return (await planHandler(session, name))(name);
}

describe("AgentSession plan-mode convergence", () => {
	it("T1/T2: an advisor concern or an idle IRC message does not wake the primary in plan mode", async () => {
		const { session, mock, advisorMock } = createPlanSession([], {
			advisorResponses: [call("advise", { note: "tighten the plan", severity: "concern" })],
		});
		session.settings.setModelRole("advisor", "anthropic/claude-sonnet-4-5");
		expect(session.setAdvisorEnabled(true)).toBe(true);

		const advisor = session.getAdvisorAgent()!;
		await advisor.prompt("inspect current turn").catch(() => {});
		await session.waitForIdle();

		expect(session.agent.state.messages.some(m => m.role === "custom" && m.customType === "advisor")).toBe(true);
		expect(mock.calls.length).toBe(0);
		expect(advisorMock!.calls.length).toBeGreaterThanOrEqual(1);
		// An idle IRC message is folded into context ("injected"), not woken.
		const message = { id: "m1", from: "peer", to: "me", body: "ping", ts: Date.now() };
		expect(await session.deliverIrcMessage(message)).toBe("injected");
		expect(session.agent.state.messages.some(m => m.role === "custom" && m.customType === "irc:incoming")).toBe(true);
		expect(mock.calls.length).toBe(0);
	});

	it("accepts a proposal while plan mode is active without an installed handler", async () => {
		const result = await approve(createPlanSession().session, "handlerless");
		expect(result.details).toMatchObject({ planFilePath: "local://handlerless-plan.md", planExists: true });
	});

	it("T4: plan rules stop reaching the model once plan mode exits, live and on restore", async () => {
		const { session, mock } = createPlanSession([call("ask")]);
		const requestText = (mockCall: MockCall | undefined) => JSON.stringify(mockCall?.context.messages);

		await run(session, "plan a harmless edit");
		session.setPlanModeState(undefined);
		await run(session, "plan mode is off; make the edit");

		expect(requestText(mock.calls[0])).toContain("Plan mode active.");
		expect(requestText(mock.calls.at(-1))).toContain("plan mode is off; make the edit");
		expect(requestText(mock.calls.at(-1))).not.toContain("Plan mode active.");
		// Persisted plan rules are not restored into model context either.
		const stale = "<critical>Plan mode active. stale</critical>";
		session.sessionManager.appendCustomMessageEntry(PLAN_MODE_CONTEXT_MESSAGE_TYPE, stale, false);
		const restored = convertToLlm(session.sessionManager.buildSessionContext().messages);
		expect(JSON.stringify(restored)).not.toContain("Plan mode active.");
	});

	it.each([
		["are bounded by the cap, then yield to the user", UNDECIDED, 3, 7],
		["are reset by a propose call", [say("planning A"), call("propose")], 2, 4],
		[
			"are reset by a propose device write",
			[say("planning A"), call("write", { path: "xd://propose", content: "test-reset" })],
			2,
			4,
		],
		["are reset by an ask call", [say("planning A"), call("ask")], 2, 4],
	])("T3: convergence reminders %s", async (_, responses, reminders, calls) => {
		const { session, mock } = createPlanSession(responses);
		session.setTodoPhases([{ name: "Plan", tasks: [{ content: "draft the plan", status: "pending" }] }]);

		await run(session, "make a plan");

		const developer = session.agent.state.messages.filter(m => m.role === "developer");
		expect(developer.filter(m => JSON.stringify(m.content).includes(REMINDER_FRAGMENT))).toHaveLength(reminders);
		expect(mock.calls.length).toBe(calls);
		expect(session.getPlanModeState()?.enabled).toBe(true);
	});

	it("keeps PlanYolo's internal write augmentation transport-only", async () => {
		const { session, isDeviceOnlyWrite, isPendingFullWriteDescription } = createPlanSession([], {
			yolo: { xdev: true, deviceOnlyWrite: true },
		});

		await run(session, "make a plan");

		expect(session.getPlanModeState()?.enabled).toBe(true);
		expect(session.getActiveToolNames()).toContain("write");
		expect(isDeviceOnlyWrite()).toBe(true);
		expect(isPendingFullWriteDescription()).toBe(false);
	});

	it("rolls back a failed PlanYolo entry, keeps a failed exit retryable, then restores the pre-plan tools", async () => {
		const rebuildGate = { fail: true };
		const { session, isDeviceOnlyWrite } = createPlanSession([], {
			yolo: { xdev: true, deviceOnlyWrite: true },
			rebuildGate,
		});

		await expect(session.prompt("make a plan")).rejects.toThrow("rebuild failed");
		expect(session.getPlanModeState()).toBeUndefined();
		expect(session.getActiveToolNames()).not.toContain("write");
		expect(isDeviceOnlyWrite()).toBe(true);

		rebuildGate.fail = false;
		await run(session, "retry the plan");
		expect(session.getPlanModeState()?.enabled).toBe(true);
		expect(session.getActiveToolNames()).toContain("write");
		expect(isDeviceOnlyWrite()).toBe(true);

		// A failed pre-plan tool restoration keeps the approval retryable with plan state intact.
		const handler = await planHandler(session, "retry");
		const activeBefore = session.getActiveToolNames();
		const mountedBefore = session.getMountedXdevToolNames();
		rebuildGate.fail = true;
		await expect(handler("retry")).rejects.toThrow("rebuild failed");
		expect(session.getPlanModeState()?.enabled).toBe(true);
		expect(session.peekPlanProposalHandler()).toBe(handler);
		expect(session.getActiveToolNames()).toEqual(activeBefore);
		expect(session.getMountedXdevToolNames()).toEqual(mountedBefore);
		rebuildGate.fail = false;
		await handler("retry");
		expect(session.getPlanModeState()).toBeUndefined();
		expect(session.getActiveToolNames()).toEqual(["read"]);
	});

	it("retains MCP tools discovered while PlanYolo is active, serializing restoration after a pending refresh", async () => {
		const session = await plannedYolo({ write: true, xdev: true });
		const entered = Promise.withResolvers<void>();
		const release = Promise.withResolvers<void>();
		const blocker = session.runToolRegistryMutation(async () => {
			entered.resolve();
			await release.promise;
		});
		await entered.promise;

		const refresh = session.refreshMCPTools([mcpTool(CHROME, "discoverable"), mcpTool(CONTEXT, "essential")]);
		const approval = approve(session, "queued-mcp");
		release.resolve();
		await Promise.all([blocker, refresh, approval]);

		expect(session.getPlanModeState()).toBeUndefined();
		expect(session.getActiveToolNames()).toEqual(expect.arrayContaining(["read", "write", CONTEXT]));
		expect(session.getMountedXdevToolNames()).toEqual([CHROME]);
		expect(session.getSelectedMCPToolNames()).toEqual([CONTEXT, CHROME]);
	});

	it("preserves late MCP selection without leaking plan-only write", async () => {
		const session = await plannedYolo({ xdev: true });
		await session.refreshMCPTools([mcpTool(CHROME, "discoverable", "write")]);
		const registeredTool = session.getToolByName(CHROME);
		expect(registeredTool).toBeDefined();

		await approve(session, "read-only-mcp");

		expect(session.getPlanModeState()).toBeUndefined();
		// Without `write` there is no xd:// transport, so the selected MCP tool stays top-level instead of mounted.
		expect(session.getActiveToolNames()).toEqual(["read", CHROME]);
		expect(session.getActiveToolNames()).not.toContain("write");
		expect(session.getMountedXdevToolNames()).toEqual([]);
		expect(session.getSelectedMCPToolNames()).toEqual([CHROME]);
		expect(session.getToolByName(CHROME)).toBe(registeredTool);
	});
});
