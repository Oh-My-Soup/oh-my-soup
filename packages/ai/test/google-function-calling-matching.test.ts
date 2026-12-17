import { expect, it } from "bun:test";
import { convertMessages } from "@oh-my-soup/pi-ai/providers/google-shared";
import type { Context, ToolCall, ToolResultMessage } from "@oh-my-soup/pi-ai/types";
import { assistantMessage, toolResult } from "./helpers/tai8";
import { geminiModel, testModel, userMessage } from "./helpers/uai7";

const direct = geminiModel("google-generative-ai", { id: "gemini-3.5-flash", input: ["text", "image"] });
const vertex = geminiModel("google-vertex", { id: "gemini-3.5-flash", input: ["text", "image"] });
const legacy = geminiModel("google-generative-ai", { id: "gemini-2.5-flash", input: ["text", "image"] });
const antigravityClaude = geminiModel("google-generative-ai", {
	id: "claude-sonnet-4-5",
	provider: "google-antigravity",
	baseUrl: "https://daily-cloudcode-pa.googleapis.com",
	input: ["text", "image"],
});
const cloudCodeAssist = (provider: "google-antigravity" | "google-gemini-cli") =>
	testModel({
		id: "gemini-3.5-flash",
		api: "google-gemini-cli",
		provider,
		baseUrl: "https://cloudcode-pa.googleapis.com",
		input: ["text", "image"],
	});
const image = (data: string) => ({ type: "image" as const, mimeType: "image/png", data });

function history(calls: ToolCall[], results: ToolResultMessage[]): Context {
	return {
		messages: [
			userMessage("Call the tool", 1000),
			assistantMessage(calls, {
				api: "google-generative-ai",
				provider: "google",
				model: "gemini-2.5-flash",
				timestamp: 2000,
			}),
			...results,
		],
	};
}

const lookup: ToolCall = {
	type: "toolCall",
	id: "call_12345_abc",
	name: "actual_tool_name",
	arguments: { query: "pi" },
};

it.each([
	["GenerateContent", direct, lookup.id],
	["Vertex", vertex, undefined],
	// Claude call IDs survive on non-Vertex Google-compatible endpoints (Antigravity).
	["Antigravity Claude", antigravityClaude, lookup.id],
] as const)(
	"matches response names to the emitted %s function call and sends only supported IDs",
	(_route, model, id) => {
		const contents = convertMessages(
			model,
			history([lookup], [toolResult(lookup.id, "result", { toolName: "stale_tool_name" })]),
		);
		const parts = contents.flatMap(turn => turn.parts ?? []);
		const call = parts.find(p => p.functionCall)?.functionCall;
		const reply = parts.find(p => p.functionResponse)?.functionResponse;
		expect(call?.name).toBe("actual_tool_name");
		expect(reply?.name).toBe("actual_tool_name");
		expect(call?.id).toBe(id);
		expect(reply?.id).toBe(id);
	},
);

it("keeps multimodal tool output inside Gemini 3 functionResponse parts", () => {
	const result = toolResult(lookup.id, "result", { toolName: lookup.name });
	result.content.push(image("base64-image-data"));
	const contents = convertMessages(direct, history([lookup], [result]));
	const reply = contents.flatMap(turn => turn.parts ?? []).find(part => part.functionResponse)?.functionResponse;
	expect(reply?.parts).toEqual([{ inlineData: { mimeType: "image/png", data: "base64-image-data" } }]);
});

function parallelHistory(name: string, output: (label: string) => ToolResultMessage["content"]): Context {
	const calls: ToolCall[] = ["a", "b"].map(label => ({
		type: "toolCall",
		id: `call_${label}`,
		name,
		arguments: { path: `/${label}` },
	}));
	const results = ["b", "a"].map((label, index) =>
		toolResult(`call_${label}`, "", { toolName: name, content: output(label), timestamp: 3000 + index }),
	);
	return history(calls, results);
}

it.each([
	["Gemini 2.5", legacy],
	["Vertex", vertex],
	["Antigravity", cloudCodeAssist("google-antigravity")],
	["Gemini CLI", cloudCodeAssist("google-gemini-cli")],
	["Gemini 3.5", direct],
] as const)("sends same-name %s results in call order", (_route, model) => {
	const contents = convertMessages(
		model,
		parallelHistory("read", label => [{ type: "text", text: `${label} body` }]),
	);
	const responses = contents.filter(turn => turn.parts?.some(part => part.functionResponse));
	expect(responses).toHaveLength(1);
	expect(responses[0]?.parts?.map(part => part.functionResponse?.response)).toEqual([
		{ output: "a body" },
		{ output: "b body" },
	]);
});

it("orders buffered Gemini < 3 tool-result images by call order", () => {
	const contents = convertMessages(
		legacy,
		parallelHistory("shot", label => [image(`image-${label}`)]),
	);
	const images = contents.flatMap(turn =>
		(turn.parts ?? []).flatMap(part => (part.inlineData ? [part.inlineData.data] : [])),
	);
	expect(images).toEqual(["image-a", "image-b"]);
});
