import type { AssistantMessage, Message, ToolResultMessage } from "@oh-my-soup/pi-ai";

/**
 * Model-facing text of a tool call the provider stream ended before it could run.
 * The provider's error (`details.upstreamError`) stays in the session for the UI.
 */
export const PROVIDER_ERROR_NOT_EXECUTED_TEXT =
	"Tool call was not executed because the provider stream ended with an error before the tool could run.";

/** {@link PROVIDER_ERROR_NOT_EXECUTED_TEXT} without its full stop: what every form of the placeholder text starts with. */
const PROVIDER_ERROR_NOT_EXECUTED = PROVIDER_ERROR_NOT_EXECUTED_TEXT.slice(0, -1);
/** Start of a placeholder text that carries the provider's error after it. */
const SYNTHETIC_TOOL_ERROR_PREFIX = `${PROVIDER_ERROR_NOT_EXECUTED}: `;

const CYBER_REFUSAL_ERROR_MESSAGE_RE =
	/\b(?:Refusal\s*\(\s*cyber\s*\)|cyber[_ ]?policy|trusted access for cyber|flagged for possible cybersecurity risk|violative\s+cyber\s+content)\b/i;

const REFUSAL_ERROR_MESSAGE_RE =
	/\b(?:Refusal\b|finish reason:\s*(?:SAFETY|BLOCKLIST|PROHIBITED_CONTENT|RECITATION|SPII)|blocked by content filters?|content[_ ]?filter|content[_ ]?policy|cyber[_ ]?policy|trusted access for cyber|flagged for possible cybersecurity risk|safety[_ ]?system|usage[_ ]?policy|violative\s+\w+\s+content)\b/i;

/** Whether an error message string describes a cyber policy/classifier refusal. */
export function isCyberRefusalErrorMessage(errorMessage: string | undefined): boolean {
	if (!errorMessage) return false;
	return CYBER_REFUSAL_ERROR_MESSAGE_RE.test(errorMessage);
}

/** Whether an assistant error message is a cyber policy/classifier refusal. */
export function isCyberRefusalMessage(message: AssistantMessage): boolean {
	if (message.stopReason !== "error") return false;
	if (
		(message.stopDetails?.type === "refusal" || message.stopDetails?.type === "sensitive") &&
		message.stopDetails.category?.toLowerCase() === "cyber"
	) {
		return true;
	}
	return isCyberRefusalErrorMessage(message.errorMessage);
}

/** Whether an error message string describes a provider content/safety refusal. */
export function isProviderRefusalErrorMessage(errorMessage: string | undefined): boolean {
	if (!errorMessage) return false;
	return REFUSAL_ERROR_MESSAGE_RE.test(errorMessage);
}

/** Detects API-level provider refusals that are terminal errors, not dialogue to replay. */
export function isProviderRefusalMessage(message: AssistantMessage): boolean {
	if (message.stopReason !== "error") return false;
	const stopType = message.stopDetails?.type;
	if (stopType === "refusal" || stopType === "sensitive" || stopType === "content_filter") return true;
	return isProviderRefusalErrorMessage(message.errorMessage);
}

/**
 * Detects the placeholder result agent-loop persists for a tool call whose
 * assistant turn ended on a provider error (`source: "assistant_stop_error"`).
 */
function isProviderErrorPlaceholder(message: ToolResultMessage): boolean {
	const details = message.details as { __synthetic?: unknown; source?: unknown } | undefined;
	return details?.__synthetic === true && details.source === "assistant_stop_error";
}

/** Whether a tool result records a call the loop never ran (placeholder details, or the legacy text form). */
function isUnexecutedSyntheticRefusalToolResult(message: Message): boolean {
	if (message.role !== "toolResult" || !message.isError) return false;
	const details = (message as { details?: { __synthetic?: boolean; executed?: boolean } }).details;
	if (details?.__synthetic === true && details.executed === false) return true;
	return message.content.some(block => block.type === "text" && block.text.startsWith(PROVIDER_ERROR_NOT_EXECUTED));
}

/**
 * Replay form of a tool result. A provider-error placeholder keeps its "not
 * executed" fact but loses the provider's error text: replaying a refusal
 * explanation ("…reverse engineering or duplicating model outputs…") feeds the
 * classifier its own verdict and makes every later turn of the session likelier
 * to be refused. Results persisted without placeholder details are scrubbed
 * only when their text carries a refusal reason.
 */
function toToolResultReplay(message: ToolResultMessage): ToolResultMessage {
	if (isProviderErrorPlaceholder(message)) {
		const only = message.content.length === 1 ? message.content[0] : undefined;
		if (only?.type === "text" && only.text === PROVIDER_ERROR_NOT_EXECUTED_TEXT) return message;
		return { ...message, content: [{ type: "text", text: PROVIDER_ERROR_NOT_EXECUTED_TEXT }] };
	}
	if (!message.isError) return message;
	let content: ToolResultMessage["content"] | undefined;
	for (let i = 0; i < message.content.length; i++) {
		const block = message.content[i];
		if (
			block.type !== "text" ||
			!block.text.startsWith(SYNTHETIC_TOOL_ERROR_PREFIX) ||
			!isProviderRefusalErrorMessage(block.text.slice(SYNTHETIC_TOOL_ERROR_PREFIX.length))
		) {
			continue;
		}
		content ??= message.content.slice();
		content[i] = { ...block, text: PROVIDER_ERROR_NOT_EXECUTED_TEXT };
	}
	return content ? { ...message, content } : message;
}

/** A refused assistant turn with the refusal reason removed, kept only for the tool calls it carries. */
function stripRefusalReason(message: AssistantMessage): AssistantMessage {
	return { ...message, errorMessage: undefined, stopDetails: undefined };
}

function hasToolCall(message: AssistantMessage): boolean {
	return message.content.some(block => block.type === "toolCall");
}

/**
 * The provider replay form of one converted message, or `undefined` when it is
 * not replayed. An API-level refusal without tool calls is dropped; one that
 * carries tool calls stays, without its refusal reason, so their results remain
 * paired. Tool results lose refusal text (see {@link toToolResultReplay}).
 *
 * This is the per-message part of the policy. {@link filterProviderReplayMessages}
 * additionally drops a cyber-refused turn together with its tool results when
 * none of its calls ran, which needs the surrounding messages.
 */
export function toProviderReplayMessage(message: Message): Message | undefined {
	if (message.role === "assistant") {
		if (!isProviderRefusalMessage(message)) return message;
		return hasToolCall(message) ? stripRefusalReason(message) : undefined;
	}
	return message.role === "toolResult" ? toToolResultReplay(message) : message;
}

/** Removes API-level provider refusals and strips refusal reasons from live provider replay. */
export function filterProviderReplayMessages(messages: readonly Message[]): Message[] {
	const out: Message[] = [];
	const droppedRefusalToolCallIds = new Set<string>();
	for (let i = 0; i < messages.length; i++) {
		const message = messages[i];
		if (message.role === "assistant") {
			if (isProviderRefusalMessage(message)) {
				const toolCallIds = message.content
					.filter(
						(block): block is Extract<AssistantMessage["content"][number], { type: "toolCall" }> =>
							block.type === "toolCall",
					)
					.map(block => block.id);
				if (toolCallIds.length === 0) continue;
				if (isCyberRefusalMessage(message)) {
					const executedCallIds = new Set<string>();
					for (let j = i + 1; j < messages.length; j++) {
						const candidate = messages[j];
						if (candidate.role !== "toolResult" || !toolCallIds.includes(candidate.toolCallId)) continue;
						if (!isUnexecutedSyntheticRefusalToolResult(candidate)) {
							executedCallIds.add(candidate.toolCallId);
						}
					}
					if (executedCallIds.size === 0) {
						for (const id of toolCallIds) droppedRefusalToolCallIds.add(id);
						continue;
					}
				}
				out.push(stripRefusalReason(message));
				continue;
			}
			out.push(message);
			continue;
		}
		if (message.role === "toolResult") {
			if (droppedRefusalToolCallIds.delete(message.toolCallId)) continue;
			out.push(toToolResultReplay(message));
			continue;
		}
		out.push(message);
	}
	return out;
}
