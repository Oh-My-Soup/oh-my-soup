import type { StreamFn } from "@oh-my-soup/pi-agent-core";
import * as ai from "@oh-my-soup/pi-ai";
import { AssistantMessageEventStream } from "@oh-my-soup/pi-ai/utils/event-stream";

/**
 * A session `sideStreamFn` that answers each side request (compaction included) from `ai.completeSimple`,
 * so tests stubbing `completeSimple` also drive requests the session routes through its side transport.
 */
export const completeSimpleSideStream: StreamFn = async (model, context, options) => {
	const message = await ai.completeSimple(model, context, options);
	const stream = new AssistantMessageEventStream();
	stream.push(
		message.stopReason === "error" || message.stopReason === "aborted"
			? { type: "error", reason: message.stopReason, error: message }
			: { type: "done", reason: message.stopReason, message },
	);
	return stream;
};
