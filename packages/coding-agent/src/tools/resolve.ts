/**
 * Staged-action finalization. The default transport is the plain-text resolution devices, written through
 * the always-available `write` tool — no tool schema, no JSON protocol:
 *
 *   write xd://resolve   reason text  → APPLY the pending staged preview
 *   write xd://reject    reason text  → DISCARD the pending staged preview
 *   write xd://propose   plan <slug>  → submit the plan for approval (plan mode)
 *
 * The same actions are also the `resolve`/`reject`/`propose` tools, which run as bash commands
 * (`resolve "<reason>"`) under the opt-in tool-command mount, or top-level without bash.
 * Nothing rides the system prompt: the preview reminder and the plan-mode prompt teach the call shape.
 */
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult, CustomMessage } from "@oh-my-soup/pi-agent-core";
import { errorMessage, isRecord, prompt } from "@oh-my-soup/pi-utils";
import { splitUrlScheme } from "../internal-urls/url-scheme";
import resolveDeviceReminderPrompt from "../prompts/system/resolve-device-reminder.md" with { type: "text" };
import resolveReminderPrompt from "../prompts/system/resolve-reminder.md" with { type: "text" };
import resolveUnsatisfiedPrompt from "../prompts/system/resolve-unsatisfied.md" with { type: "text" };
import type { Tool, ToolSession } from ".";
import {
	PROPOSE_COMMAND_NAME,
	PROPOSE_DEVICE_NAME,
	REJECT_COMMAND_NAME,
	REJECT_DEVICE_NAME,
	RESOLVE_COMMAND_NAME,
	RESOLVE_DEVICE_NAME,
	type ResolutionDeviceName,
	type ResolveAction,
	type ResolveDetails,
	type ResolveInvocation,
} from "./details/resolve";
import { earlierCalls, everyCall } from "./earlier-calls";
import { unwrapHashlineHeaderPath } from "./hashline-header-path";
import { createReportIssueTool, isAutoQaEnabled } from "./report-tool-issue";
import { toolCommandCallName, toolCommandDispatches } from "./tool-commands";
import { ToolError } from "./tool-errors";
import { parseXdUrl, XD_URL_PREFIX } from "./xd-url";
import type { XdevDispatch } from "./xdev";

/** The plain-text resolution device URLs (`xd://resolve`, …). */
export const RESOLVE_DEVICE_PATH = `${XD_URL_PREFIX}${RESOLVE_DEVICE_NAME}`;
export const REJECT_DEVICE_PATH = `${XD_URL_PREFIX}${REJECT_DEVICE_NAME}`;
export const PROPOSE_DEVICE_PATH = `${XD_URL_PREFIX}${PROPOSE_DEVICE_NAME}`;

/**
 * Model-visible banner on a staged preview: its diff matches applied-edit output, so without it the model reads the
 * change as applied. Names the resolution devices, which every session with `write` can reach.
 */
export const PREVIEW_PENDING_NOTICE = `Staged as a proposal — files NOT modified yet. To apply: write a one-sentence reason to ${RESOLVE_DEVICE_PATH}. To discard: write to ${REJECT_DEVICE_PATH}.`;

/** One-line usage string returned by `read xd://<device>` — the only "docs" these devices carry. */
export function resolutionDeviceUsage(device: ResolutionDeviceName): string {
	switch (device) {
		case RESOLVE_DEVICE_NAME:
			return `Write a one-sentence reason as plain text to ${RESOLVE_DEVICE_PATH} to APPLY the pending staged action (e.g. a tool preview).`;
		case REJECT_DEVICE_NAME:
			return `Write a one-sentence reason as plain text to ${REJECT_DEVICE_PATH} to DISCARD the pending staged action (e.g. a tool preview).`;
		case PROPOSE_DEVICE_NAME:
			return `Write your plan's <slug> (matching local://<slug>-plan.md) as plain text to ${PROPOSE_DEVICE_PATH} to submit the plan for approval. Valid only while plan mode is active.`;
	}
}

/** Handler installed by plan mode; `xd://propose` and `propose` hand the plan title to it. */
export type PlanProposalHandler = (title: string) => Promise<AgentToolResult<unknown>>;

type ToolCallLike = { name: string; arguments?: Record<string, unknown> };

/** Path of a (possibly partial) write tool call, or undefined. */
function toolCallWritePath(toolCall: ToolCallLike): string | undefined {
	if (toolCall.name !== "write") return undefined;
	const args = toolCall.arguments;
	return typeof args?.path === "string" ? args.path : typeof args?.file_path === "string" ? args.file_path : undefined;
}

/** Device a `write` tool call targets (`xd://<name>`), or undefined; lets loop exemptions skip only device writes. */
export function writeDeviceName(toolCall: ToolCallLike): string | undefined {
	const path = toolCallWritePath(toolCall);
	if (path === undefined) return undefined;
	const target = unwrapHashlineHeaderPath(path);
	return splitUrlScheme(target)?.scheme === "xd" ? (parseXdUrl(target)?.name ?? undefined) : undefined;
}

/**
 * The XdevDispatch metadata carried on a completed `write` execution result, or `undefined` when the execution
 * was not a device dispatch. Consumers check `.tool` (e.g. `PROPOSE_DEVICE_NAME` for plan-mode decision tracking
 * and the event controller's plan-approval hook).
 */
export function writeDeviceDispatch(toolName: string, result: unknown): XdevDispatch | undefined {
	if (toolName !== "write") return undefined;
	if (!isRecord(result) || !isRecord(result.details)) return undefined;
	const xdev = result.details.xdev;
	if (!isRecord(xdev) || typeof xdev.tool !== "string" || (xdev.mode !== "help" && xdev.mode !== "execute")) {
		return undefined;
	}
	// Envelope verified above; the write tool stored a real XdevDispatch here.
	return xdev as unknown as XdevDispatch;
}

interface StagedAction {
	label: string;
	sourceToolName: string;
	apply(reason: string): Promise<AgentToolResult<unknown>>;
	reject?(reason: string): Promise<AgentToolResult<unknown> | undefined>;
}

function isResolutionCommand(name: string | undefined): boolean {
	return name === RESOLVE_COMMAND_NAME || name === REJECT_COMMAND_NAME;
}

/**
 * Whether a tool call finalizes the pending preview: a `write` to `xd://resolve`/`xd://reject`, or `resolve`/`reject`
 * run directly or via `bash` (SoftToolRequirement compliance check; a plain `write` elsewhere resolves nothing).
 */
export function isPreviewResolutionToolCall(toolCall: ToolCallLike): boolean {
	if (toolCall.name === "write") {
		const device = writeDeviceName(toolCall);
		return device === RESOLVE_DEVICE_NAME || device === REJECT_DEVICE_NAME;
	}
	return isResolutionCommand(toolCommandCallName(toolCall) ?? toolCall.name);
}

/** Whether an assistant tool call submits the plan: a `write` to `xd://propose`, or `propose` run directly or as a `bash` command. */
export function isProposeToolCall(toolCall: ToolCallLike): boolean {
	if (toolCall.name === "write") return writeDeviceName(toolCall) === PROPOSE_DEVICE_NAME;
	return (toolCommandCallName(toolCall) ?? toolCall.name) === PROPOSE_COMMAND_NAME;
}

function parseResolveInvocation(value: Record<string, unknown>): ResolveInvocation | undefined {
	const { action, reason } = value;
	return (action === "apply" || action === "discard") && typeof reason === "string" ? { action, reason } : undefined;
}

function parseResolveDetails(value: unknown): ResolveDetails | undefined {
	if (!isRecord(value)) return undefined;
	const invocation = parseResolveInvocation(value);
	if (!invocation) return undefined;
	const { sourceToolName, label } = value;
	return {
		...invocation,
		...(typeof sourceToolName === "string" ? { sourceToolName } : {}),
		...(typeof label === "string" ? { label } : {}),
		...("sourceResultDetails" in value ? { sourceResultDetails: value.sourceResultDetails } : {}),
	};
}

/** Resolution details of a completed `resolve`/`reject`: a `write xd://resolve|reject` dispatch, a direct call, or the last one dispatched by `bash`. */
export function resolveDispatchDetails(toolName: string, result: unknown): ResolveDetails | undefined {
	if (toolName === "write") {
		const dispatch = writeDeviceDispatch(toolName, result);
		if (!dispatch || (dispatch.tool !== RESOLVE_DEVICE_NAME && dispatch.tool !== REJECT_DEVICE_NAME))
			return undefined;
		return parseResolveDetails(dispatch.inner);
	}
	if (isResolutionCommand(toolName)) return isRecord(result) ? parseResolveDetails(result.details) : undefined;
	for (const dispatch of toolCommandDispatches(toolName, result).toReversed()) {
		if (dispatch.mode !== "execute" || !isResolutionCommand(dispatch.tool)) continue;
		const details = parseResolveDetails(dispatch.inner);
		if (details) return details;
	}
	return undefined;
}

/**
 * Details of a successful `propose`: a `write xd://propose` dispatch, a direct call, or the last one dispatched by
 * `bash`; `undefined` when no plan was submitted.
 */
export function proposeDispatchDetails(toolName: string, result: unknown): unknown {
	if (toolName === "write") {
		if (isRecord(result) && result.isError === true) return undefined;
		const dispatch = writeDeviceDispatch(toolName, result);
		return dispatch?.tool === PROPOSE_DEVICE_NAME && dispatch.mode === "execute" ? dispatch.inner : undefined;
	}
	if (toolName === PROPOSE_COMMAND_NAME) {
		return isRecord(result) && result.isError !== true ? result.details : undefined;
	}
	return toolCommandDispatches(toolName, result).findLast(
		dispatch => dispatch.tool === PROPOSE_COMMAND_NAME && dispatch.mode === "execute" && dispatch.exitCode === 0,
	)?.inner;
}

/** Monotonic suffix making each staged preview's pending-invoker id unique, so stacked previews never clobber one another. */
let pendingPreviewSeq = 0;

/**
 * Register a staged preview's handler as a pending invoker that `resolve`/`reject` dispatch to. Non-forcing:
 * the agent-loop forces a call only if the model declines, so a compliant turn keeps tool_choice and the prompt cache.
 */
export function queueResolveHandler(session: ToolSession, options: StagedAction): void {
	const queue = session.getToolChoiceQueue?.();
	if (!queue) return;
	const { sourceToolName, label } = options;
	const id = `pending-action:${sourceToolName}:${pendingPreviewSeq++}`;
	const onInvoked = async (input: unknown): Promise<AgentToolResult<ResolveDetails>> => {
		const invocation = isRecord(input) ? parseResolveInvocation(input) : undefined;
		if (!invocation) throw new ToolError("Invalid resolution: expected an action and a reason.");
		const { action, reason } = invocation;
		let result: AgentToolResult<unknown> | undefined;
		if (action === "apply") {
			try {
				result = await options.apply(reason);
			} catch (error) {
				// Keep the preview pending under the SAME id so the model can reject or fix-and-retry
				// (e.g. overlapping ast_edit replacements); the rethrow skips the removal below.
				try {
					queue.registerPendingInvoker(id, sourceToolName, onInvoked);
				} catch {
					// Requeue failure must not mask the original apply failure.
				}
				if (error instanceof ToolError) throw error;
				throw new ToolError(`Apply failed: ${errorMessage(error)}`);
			}
		} else {
			result = await options.reject?.(reason);
		}
		// Resolved: consume the staged action exactly once.
		queue.removePendingInvoker(id);
		const details: ResolveDetails = { action, reason, sourceToolName, label };
		if (result == null)
			return { content: [{ type: "text", text: `Discarded: ${label}. Reason: ${reason}` }], details };
		const sourceResult = result.details != null ? { sourceResultDetails: result.details } : {};
		return { ...result, details: { ...details, ...sourceResult } };
	};
	queue.registerPendingInvoker(id, sourceToolName, onInvoked);
}

/**
 * The preview reminder, delivered via `SoftToolRequirement.reminder` as a mid-history append that keeps the cached
 * prefix. Teaches the transport the session mounts: `write xd://resolve|reject` under xdev (the default), the
 * `resolve`/`reject` bash commands under the opt-in command mount, else the top-level tools.
 */
export function buildResolveReminderMessage(
	session: Pick<ToolSession, "toolCommands" | "xdev">,
	sourceToolName: string,
): CustomMessage {
	const isCommand = session.toolCommands !== undefined;
	const content =
		session.xdev !== undefined && !isCommand
			? prompt.render(resolveDeviceReminderPrompt, { toolName: sourceToolName })
			: prompt.render(resolveReminderPrompt, { toolName: sourceToolName, isCommand, bashToolName: "bash" });
	return {
		role: "custom",
		customType: "resolve-reminder",
		content: content.trim(),
		display: false,
		details: { toolName: sourceToolName },
		attribution: "agent",
		timestamp: Date.now(),
	};
}

/** Skipped-result notice for a `bash` call, made while a preview is pending, whose leading command is not `resolve`/`reject`. */
export function buildResolveUnsatisfiedNotice(toolCall: ToolCallLike, sourceToolName: string): string {
	const invokedCommand = toolCommandCallName(toolCall);
	const vars = { toolName: sourceToolName, transportToolName: toolCall.name, invokedCommand };
	return prompt.render(resolveUnsatisfiedPrompt, vars).trim();
}

function isAgentToolResult(value: unknown): value is AgentToolResult<unknown> {
	return isRecord(value) && Array.isArray(value.content);
}

/**
 * Apply or discard the pending staged action; with nothing pending, discarding succeeds (the end-state holds) and
 * applying fails. `viaDevice` names the `xd://` devices instead of the commands in those messages.
 */
async function resolvePendingAction(
	session: ToolSession,
	action: ResolveAction,
	rawReason: string,
	viaDevice = false,
): Promise<AgentToolResult<unknown>> {
	const reason = rawReason.trim();
	const invoker = session.peekQueueInvoker?.() ?? session.peekPendingInvoker?.();
	if (invoker) {
		const result = await invoker({ action, reason } satisfies ResolveInvocation);
		if (!isAgentToolResult(result)) throw new ToolError("The pending action returned no result.");
		return result;
	}
	session.clearPendingInvokers?.();
	const proposeHint = session.peekPlanProposalHandler?.()
		? viaDevice
			? ` To submit the plan for approval, write its title to ${PROPOSE_DEVICE_PATH} instead.`
			: ` To submit the plan for approval, use \`${PROPOSE_COMMAND_NAME}\` with its title instead.`
		: "";
	if (action === "apply") {
		const resolveRef = viaDevice ? RESOLVE_DEVICE_PATH : `\`${RESOLVE_COMMAND_NAME}\``;
		throw new ToolError(
			`No pending action to apply — ${resolveRef} is only valid while a staged preview is pending.${proposeHint}`,
		);
	}
	const text = `Nothing to reject; no pending action remains.${proposeHint}`;
	return { content: [{ type: "text", text }], details: { action, reason } satisfies ResolveDetails };
}

/**
 * Execute a resolution-device write. `text` is the raw plain-text body:
 * - `xd://resolve` / `xd://reject` → the reason; dispatches to the pending preview invoker (in-flight queue
 *   directive first).
 * - `xd://propose` → the plan title; dispatches to the plan-proposal handler installed by plan mode.
 */
export async function dispatchResolutionDevice(
	session: ToolSession,
	device: ResolutionDeviceName,
	text: string,
): Promise<{ result: AgentToolResult<unknown>; xdev: XdevDispatch }> {
	const body = text.trim();
	if (device === PROPOSE_DEVICE_NAME) {
		const handler = session.peekPlanProposalHandler?.();
		if (!handler) {
			throw new ToolError(
				`No plan is awaiting approval — ${PROPOSE_DEVICE_PATH} only accepts a plan title while plan mode is active.`,
			);
		}
		const result = await handler(body);
		return { result, xdev: { tool: device, mode: "execute", args: { title: body }, inner: result.details } };
	}
	const action: ResolveAction = device === RESOLVE_DEVICE_NAME ? "apply" : "discard";
	const result = await resolvePendingAction(session, action, body, true);
	return { result, xdev: { tool: device, mode: "execute", args: { reason: body }, inner: result.details } };
}

const reasonSchema = (gerund: string) =>
	type({
		reason: type("string").describe(`One-sentence reason for ${gerund} the pending staged action.`),
		"+": "reject",
	});
const resolveSchema = reasonSchema("applying");
const rejectSchema = reasonSchema("discarding");

const proposeSchema = type({
	title: type("string").describe("Plan slug matching local://<slug>-plan.md."),
	"+": "reject",
});

const COMMAND_TOOL_FLAGS = { strict: true, intent: "omit", approval: "read" } as const;
const STAGED_ACTION_TOOLS = [
	{ action: "apply", name: RESOLVE_COMMAND_NAME, label: "Resolve", verb: "Apply", parameters: resolveSchema },
	{ action: "discard", name: REJECT_COMMAND_NAME, label: "Reject", verb: "Discard", parameters: rejectSchema },
] as const;

/** Tools behind the session's single-string special commands: `resolve`, `reject`, `propose`, and `report_issue` under Auto-QA. */
export function specialToolCommands(session: ToolSession): Tool[] {
	const tools: Tool[] = STAGED_ACTION_TOOLS.map(
		({ action, name, label, verb, parameters }): AgentTool<typeof resolveSchema> => ({
			...COMMAND_TOOL_FLAGS,
			name,
			label,
			summary: `${verb} the pending staged action`,
			description: `${verb} the pending staged action (e.g. a tool preview), giving a one-sentence reason.`,
			parameters,
			execute: async (_toolCallId, params) => resolvePendingAction(session, action, params.reason),
		}),
	);
	const propose: AgentTool<typeof proposeSchema> = {
		...COMMAND_TOOL_FLAGS,
		name: PROPOSE_COMMAND_NAME,
		label: "Propose",
		summary: "Submit the plan for approval",
		description:
			"Submit the plan for approval by its <slug> (matching local://<slug>-plan.md). Valid only while plan mode is active.",
		parameters: proposeSchema,
		async execute(_toolCallId, params, signal, _onUpdate, context) {
			// The plan is what this turn produced: everything the model sent before it, its plan write included,
			// lands first (#22180).
			const earlier = earlierCalls(context, signal, everyCall);
			if (earlier) await earlier;
			const handler = session.peekPlanProposalHandler?.();
			if (!handler) {
				throw new ToolError(
					`No plan is awaiting approval — \`${PROPOSE_COMMAND_NAME}\` only accepts a plan title while plan mode is active.`,
				);
			}
			// Plan mode needs the verdict as the calling run's own result: a run backgrounded while the user
			// decides ends the turn undecided, and the agent proposes again (#21296).
			const release = context?.awaitingVerdict?.();
			try {
				return await handler(params.title.trim());
			} finally {
				release?.();
			}
		},
	};
	tools.push(propose);
	if (isAutoQaEnabled(session.settings)) tools.push(createReportIssueTool(session));
	return tools;
}
