import { expect, test } from "bun:test";
import { buildModel } from "../src/build";
import { seedModels } from "../src/compat/providers";
import type { Api } from "../src/types";
import { spec } from "./helpers/ucatalog2";

const probe = (provider: string, api: Api, id = "policy-probe") => buildModel(spec(api, provider, id));

test.each([
	// Local speech, dictation, and tiny role candidates.
	["local", "kokoro", "tts"],
	["local", "phonon-31m", "tts"],
	["local", "parakeet-tdt-0.6b-v3", "stt"],
	["local", "nemotron-streaming-en-0.6b", "stt"],
	["local", "whisper-large-v3-turbo", "stt"],
	["local", "lfm2.5-230m", "tiny"],
	// Hosted seeds keep the kinds their dedicated runners require.
	["openai-codex", "gpt-image-2", "image"],
	["google-antigravity", "gemini-3-pro-image", "image"],
	["deepinfra", "black-forest-labs/FLUX-2-pro", "image"],
	["deepinfra", "hexgrad/Kokoro-82M", "tts"],
	["deepinfra", "Qwen/Qwen3-TTS", "tts"],
	["deepinfra", "sesame/csm-1b", "tts"],
	["xai", "grok-tts", "tts"],
	["xai-oauth", "grok-imagine-image", "image"],
	["xai-oauth", "grok-tts", "tts"],
] as const)("seed %s/%s builds as kind %s", (provider, id, kind) => {
	expect(buildModel(seedModels(provider).find(model => model.id === id)!).kind).toBe(kind);
});

test("discovered Antigravity image SKUs build as image models while sibling Flash SKUs stay chat", () => {
	// Antigravity discovery emits image SKUs as text-only rows without a kind.
	expect(probe("google-antigravity", "google-gemini-cli", "gemini-3.1-flash-image").kind).toBe("image");
	expect(probe("google-antigravity", "google-gemini-cli", "gemini-3.1-flash-lite").kind).toBeUndefined();
});

test("api-level kinds and chat providers' grounding capability", () => {
	expect(probe("typesafe", "typesafe").kind).toBe("judge");
	expect(probe("web", "web-search").kind).toBe("search");
	const grounding = [
		["google", "google-generative-ai", "gemini"],
		["google-antigravity", "google-gemini-cli", "gemini"],
		["anthropic", "anthropic-messages", "anthropic"],
		["openai-codex", "openai-codex-responses", "codex"],
		["xai", "openai-responses", "xai"],
		["xai-oauth", "openai-responses", "xai"],
		["openrouter", "openrouter", "openrouter"],
	] as const;
	for (const [provider, api, webSearch] of grounding) expect(probe(provider, api).webSearch).toBe(webSearch);
	// OpenAI grounding excludes Realtime-only models from Responses web search.
	expect(probe("openai", "openai-responses", "gpt-6-luna").webSearch).toBe("openai");
	expect(probe("openai", "openai-responses", "gpt-realtime-2.1").webSearch).toBeUndefined();
});
