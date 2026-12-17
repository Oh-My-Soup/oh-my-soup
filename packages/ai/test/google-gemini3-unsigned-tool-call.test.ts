import { expect, it } from "bun:test";
import { convertMessages } from "@oh-my-soup/pi-ai/providers/google-shared";
import type { Model, ModelSpec, ToolCall } from "@oh-my-soup/pi-ai/types";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { testModel, userMessage } from "./helpers/uai7";
import { assistantTurn } from "./helpers/uai8";

const real = "QUJDRA==";
const skip = "skip_thought_signature_validator";
const base64 = Buffer.from(skip).toString("base64");
type Api = "google-generative-ai" | "google-gemini-cli" | "google-vertex";
const vertex = "google-vertex";
const gemini = "google-generative-ai";
const cca = "google-gemini-cli";
const v3 = "gemini-3-flash";

// #9638 and #10602: public Gemini needs a signature on every call; Cloud Code Assist (Antigravity)
// and Vertex only need the first.
it.each([
	[
		cca,
		"google-antigravity",
		"gemini-3.7-flash",
		[real, undefined, undefined],
		[real, undefined, undefined],
		undefined,
	],
	[cca, "google-antigravity", "gemini-3.7-flash", [undefined], [skip], undefined],
	[vertex, vertex, v3, [real, undefined, undefined], [real, undefined, undefined], undefined],
	[vertex, vertex, v3, [undefined], [skip], undefined],
	[vertex, vertex, v3, [undefined, undefined], [skip, undefined], undefined],
	[vertex, "corp-vertex", "gemini-3.8-flash", [undefined], [skip], undefined],
	[vertex, vertex, "gemini-2.5-flash", [undefined], [undefined], undefined],
	[gemini, "google", v3, [real, undefined, undefined], [real, skip, skip], undefined],
	[gemini, "google", v3, [undefined], [skip], undefined],
	[gemini, "build", "gemini-3.7-flash", [undefined], [skip], undefined],
	[gemini, "gateway", "gemini-3.8-flash", [real, undefined], [real, base64], { base64SkipThoughtSignature: true }],
] satisfies [Api, string, string, (string | undefined)[], (string | undefined)[], ModelSpec<Api>["compat"]][])(
	"encodes thought signatures on %s via %s/%s: %j",
	(api, provider, id, signatures, expected, compat) => {
		const model = testModel({ api, provider, id, reasoning: true, compat });
		const content: ToolCall[] = signatures.map((thoughtSignature, i) => ({
			type: "toolCall",
			id: `call_${i}`,
			name: "grep",
			arguments: { pattern: "x" },
			thoughtSignature,
		}));
		const encoded = convertMessages(model, {
			messages: [
				userMessage("Search"),
				assistantTurn({
					api,
					provider,
					model: id,
					content,
					stopReason: "toolUse",
				}),
			],
		});
		const calls = encoded.find(turn => turn.role === "model")?.parts?.filter(part => part.functionCall);
		expect(calls?.map(part => part.thoughtSignature)).toEqual(expected);
	},
);

it("carries the first-call bypass policy on the bundled CCA catalog entry", () => {
	// The runtime consumes models.json rows verbatim, so the baked compat — not
	// the KDL — is what actually reaches convertMessages for a selected model.
	const model = getBundledModel<"google-gemini-cli">("google-antigravity", "gemini-3.7-flash");
	expect(model.compat.requiresSkipThoughtSignatureOnFirstFunctionCall).toBe(true);
	const encoded = convertMessages(model as Model<Api>, {
		messages: [
			userMessage("Search"),
			assistantTurn({
				api: cca,
				provider: "google-antigravity",
				model: "gemini-3.7-flash",
				content: [{ type: "toolCall", id: "call_0", name: "grep", arguments: { pattern: "x" } }],
				stopReason: "toolUse",
			}),
		],
	});
	const calls = encoded.find(turn => turn.role === "model")?.parts?.filter(part => part.functionCall);
	expect(calls?.map(part => part.thoughtSignature)).toEqual([skip]);
});
