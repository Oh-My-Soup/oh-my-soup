import { describe, expect, it } from "bun:test";
import { wrapInbandToolStream } from "../src/dialect/owned-stream";
import type { ToolCall } from "../src/types";
import { AssistantMessageEventStream } from "../src/utils/event-stream";
import { assistant } from "./helpers/uai5";

const TOOLS = [
	{
		name: "echo",
		description: "Echo a message.",
		parameters: {
			type: "object",
			properties: { msg: { type: "string" } },
			required: ["msg"],
		},
	},
];

const TOOL_CALL_TEXT = "<tool_call>echo\n<arg_key>msg</arg_key>\n<arg_value>hi</arg_value>\n</tool_call>\n";
const FABRICATION_TEXT = "<tool_response>\nFAKE RESULT\n</tool_response>";

// An assistant turn that issues one real tool call, then hallucinates its own
// tool result (the fabrication boundary).
function makeInner(): AssistantMessageEventStream {
	const inner = new AssistantMessageEventStream();
	const seed = assistant([]);
	inner.push({ type: "start", partial: seed });
	inner.push({ type: "text_delta", contentIndex: 0, delta: TOOL_CALL_TEXT, partial: seed });
	inner.push({ type: "text_delta", contentIndex: 0, delta: FABRICATION_TEXT, partial: seed });
	const full = assistant([{ type: "text", text: TOOL_CALL_TEXT + FABRICATION_TEXT }]);
	inner.push({ type: "done", reason: "stop", message: full });
	inner.end(full);
	return inner;
}

describe("wrapInbandToolStream fabrication handling", () => {
	it.each([
		[undefined, true],
		[false, false],
	] as const)("drops fabricated results with abortOnFabrication=%s", async (option, expected) => {
		let aborted = false;
		const wrapped = wrapInbandToolStream(
			makeInner(),
			TOOLS,
			"glm",
			() => {
				aborted = true;
			},
			option,
		);
		const { content } = await wrapped.result();
		expect(aborted).toBe(expected);
		expect(content.filter(block => block.type === "toolCall")).toEqual([
			expect.objectContaining({ name: "echo", arguments: { msg: "hi" } }),
		]);
		expect(
			content
				.filter(block => block.type === "text")
				.map(block => block.text)
				.join(""),
		).not.toContain("FAKE RESULT");
	});

	it("detects a split emoji result marker after retaining the real call", async () => {
		const call = '🔧echo {"msg":"hi"}\n';
		const fabricated = "📦result echo 📬\nFAKE RESULT\n📬";
		const inner = new AssistantMessageEventStream();
		const seed = assistant([]);
		inner.push({ type: "start", partial: seed });
		inner.push({ type: "text_delta", contentIndex: 0, delta: call, partial: seed });
		inner.push({ type: "text_delta", contentIndex: 0, delta: "📦res", partial: seed });
		inner.push({ type: "text_delta", contentIndex: 0, delta: fabricated.slice("📦res".length), partial: seed });
		const full = assistant([{ type: "text", text: call + fabricated }]);
		inner.push({ type: "done", reason: "stop", message: full });
		inner.end(full);

		let aborted = false;
		const message = await wrapInbandToolStream(inner, TOOLS, "emoji", () => {
			aborted = true;
		}).result();

		expect(aborted).toBe(true);
		const calls = message.content.filter((block): block is ToolCall => block.type === "toolCall");
		expect(calls).toHaveLength(1);
		expect(calls[0]).toMatchObject({ name: "echo", arguments: { msg: "hi" } });
		const text = message.content.map(block => (block.type === "text" ? block.text : "")).join("");
		expect(text).not.toContain("FAKE RESULT");
	});

	it("does not treat a result marker inside call arguments as fabrication", async () => {
		const call = '🔧echo {"msg":"📦result echo"}\n';
		const inner = new AssistantMessageEventStream();
		const seed = assistant([]);
		inner.push({ type: "start", partial: seed });
		inner.push({ type: "text_delta", contentIndex: 0, delta: call, partial: seed });
		const full = assistant([{ type: "text", text: call }]);
		inner.push({ type: "done", reason: "stop", message: full });
		inner.end(full);

		let aborted = false;
		const message = await wrapInbandToolStream(inner, TOOLS, "emoji", () => {
			aborted = true;
		}).result();

		expect(aborted).toBe(false);
		const calls = message.content.filter((block): block is ToolCall => block.type === "toolCall");
		expect(calls).toHaveLength(1);
		expect(calls[0]).toMatchObject({ name: "echo", arguments: { msg: "📦result echo" } });
	});
});
