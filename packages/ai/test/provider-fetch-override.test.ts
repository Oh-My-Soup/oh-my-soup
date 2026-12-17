import { expect, it, spyOn } from "bun:test";
import { streamOpenAICompletions } from "@oh-my-soup/pi-ai/providers/openai-completions";
import { streamOpenAIResponses } from "@oh-my-soup/pi-ai/providers/openai-responses";
import * as providerRegistry from "@oh-my-soup/pi-ai/registry/registry";
import { stream, streamSimple } from "@oh-my-soup/pi-ai/stream";
import type { FetchImpl } from "@oh-my-soup/pi-ai/types";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { ResponsesWebSocketConnection } from "../src/providers/responses-websocket-connection";
import { chatSse, recordingFetch, responsesSse, sseResponse } from "./helpers/tai12";
import { testModel, userMessage } from "./helpers/uai7";

const context = { messages: [userMessage("Say hello")] };
const apiKey = "test-key";

it("authenticates through the provider transport while explicit overrides take precedence", async () => {
	let requiredTransport = "provider";
	const server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		async fetch(request) {
			if (request.headers.get("x-required-transport") !== requiredTransport) {
				return Response.json({ error: { message: "Required transport was bypassed" } }, { status: 403 });
			}
			const body = (await request.json()) as { request: { contents: { parts: { text?: string }[] }[] } };
			const input = body.request.contents
				.flatMap(content => content.parts)
				.map(part => part.text ?? "")
				.join("");
			return sseResponse([
				{
					response: {
						candidates: [
							{ content: { role: "model", parts: [{ text: input.toUpperCase() }] }, finishReason: "STOP" },
						],
					},
				},
			]);
		},
	});
	const model = testModel({
		id: "gemini-2.5-flash",
		name: "Local transport fixture",
		api: "google-gemini-cli",
		provider: "google-gemini-cli",
		baseUrl: server.url.origin,
		contextWindow: 10000,
		maxTokens: 100,
	});
	const authenticatedFetch =
		(transport: string): FetchImpl =>
		async (input, init) => {
			const request = input instanceof Request ? new Request(input, init) : new Request(input.toString(), init);
			request.headers.set("x-required-transport", transport);
			return fetch(request);
		};
	// `google-gemini-cli` is no longer a login provider; borrow the registered
	// definition of the provider that ships a default transport (Antigravity) and
	// swap in a fixture transport for this model's provider id.
	const lookup = providerRegistry.getProviderDefinition;
	const template = lookup("google-antigravity");
	if (!template?.fetch) throw new Error("Antigravity provider transport is not registered");
	const definition = { ...template, id: model.provider, fetch: authenticatedFetch("provider") };
	const lookupSpy = spyOn(providerRegistry, "getProviderDefinition").mockImplementation(id =>
		id === model.provider ? definition : lookup(id),
	);
	try {
		const apiKey = JSON.stringify({ token: "fixture-only", projectId: "fixture-project" });
		for (const send of [stream<"google-gemini-cli">, streamSimple<"google-gemini-cli">]) {
			requiredTransport = "provider";
			const normal = await send(model, context, { apiKey }).result();
			expect(normal.stopReason).toBe("stop");
			expect(normal.content).toEqual([{ type: "text", text: "SAY HELLO" }]);
			requiredTransport = "explicit";
			const overridden = await send(model, context, { apiKey, fetch: authenticatedFetch("explicit") }).result();
			expect(overridden.stopReason).toBe("stop");
			expect(overridden.content).toEqual([{ type: "text", text: "SAY HELLO" }]);
		}
	} finally {
		lookupSpy.mockRestore();
		server.stop(true);
	}
});

it("routes Chat Completions requests through the custom fetch", async () => {
	const model = {
		...getBundledModel<"openai-completions">("openai", "gpt-4o-mini"),
		api: "openai-completions",
	} as const;
	const { urls, fetch } = recordingFetch(() => chatSse("hi"));
	const result = await streamOpenAICompletions(model, context, { apiKey, fetch }).result();
	expect(result.stopReason).toBe("stop");
	expect(urls).toEqual(["https://api.openai.com/v1/chat/completions"]);
});

it("uses custom fetch for Responses without opening a WebSocket", async () => {
	const model = getBundledModel<"openai-responses">("openai", "gpt-5-mini");
	const { urls, fetch } = recordingFetch(() => responsesSse("hi"));
	const connect = spyOn(ResponsesWebSocketConnection.prototype, "connect").mockImplementation(() => {
		throw new Error("A custom fetch without WS opt-in must not open a socket");
	});
	try {
		const result = await streamOpenAIResponses(model, context, { apiKey, fetch }).result();
		expect(result.stopReason).toBe("stop");
		expect(result.content).toContainEqual(expect.objectContaining({ type: "text", text: "hi" }));
		expect(urls).toEqual(["https://api.openai.com/v1/responses"]);
		expect(connect).not.toHaveBeenCalled();
	} finally {
		connect.mockRestore();
	}
});
