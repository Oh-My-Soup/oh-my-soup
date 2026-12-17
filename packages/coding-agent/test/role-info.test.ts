import { describe, expect, test } from "bun:test";
import type { Model } from "@oh-my-soup/pi-ai";
import { buildModel } from "@oh-my-soup/pi-catalog/build";
import { getRoleInfo } from "@oh-my-soup/pi-coding-agent/config/model-roles";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";

function makeModel(id: string, metadata: Partial<Pick<Model, "api" | "kind" | "webSearch">> = {}): Model {
	return buildModel({
		id,
		name: id,
		api: "ollama-chat",
		provider: "fixture",
		baseUrl: "https://example.com",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 1024,
		...metadata,
	});
}

const fixtures = [
	makeModel("chat"),
	makeModel("explicit-chat", { kind: "chat" }),
	makeModel("grounded-chat", { webSearch: "gemini" }),
	...(["tiny", "image", "search", "tts", "judge"] as const).map(kind => makeModel(kind, { kind })),
	makeModel("local-dictation", { api: "local-inference", kind: "stt" }),
	makeModel("cloud-dictation", { api: "openai-transcriptions", kind: "stt" }),
];
const chatKinds = ["chat", "explicit-chat", "grounded-chat"];

function acceptedIds(role: string, settings: Settings): string[] {
	return fixtures.filter(getRoleInfo(role, settings).accepts).map(model => model.id);
}

describe("getRoleInfo", () => {
	test("built-in roles accept models by capability", () => {
		const settings = Settings.isolated({});

		expect(getRoleInfo("default", settings)).toMatchObject({ name: "Default", color: "success", tag: "DEFAULT" });
		expect(getRoleInfo("smol", settings)).toMatchObject({ name: "Fast", color: "warning", tag: "SMOL" });
		expect(getRoleInfo("slow", settings)).toMatchObject({ name: "Thinking", color: "accent", tag: "SLOW" });
		expect(acceptedIds("default", settings)).toEqual(chatKinds);
		for (const role of ["tiny", "memory"]) expect(acceptedIds(role, settings)).toEqual([...chatKinds, "tiny"]);
		expect(acceptedIds("image", settings)).toEqual(["image"]);
		expect(acceptedIds("web", settings)).toEqual(["grounded-chat", "search"]);
		expect(acceptedIds("speech", settings)).toEqual(["tts"]);
		expect(acceptedIds("dictation", settings)).toEqual(["local-dictation", "cloud-dictation"]);
		expect(acceptedIds("judge", settings)).toEqual(["chat", "explicit-chat", "grounded-chat", "tiny", "judge"]);
	});

	test("restricts the web role to pure search engines when providers.webSearchEnginesOnly is enabled", () => {
		const hostedPlaceholder = buildModel({
			id: "hosted",
			name: "Session model",
			api: "web-search",
			provider: "web",
			baseUrl: "web://search",
			kind: "search",
			reasoning: false,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 0,
			maxTokens: 0,
		});
		const settings = Settings.isolated({ "providers.webSearchEnginesOnly": true });
		const accepts = getRoleInfo("web", settings).accepts;

		expect([...fixtures, hostedPlaceholder].filter(accepts).map(model => model.id)).toEqual(["search"]);
	});

	test("custom metadata overrides presentation without widening model acceptance", () => {
		const settings = Settings.isolated({
			modelTags: {
				smol: { name: "My Smol", color: "success", hidden: true },
				custom: { name: "My Custom Tag", color: "error", hidden: true },
				another: { name: "Another Tag" },
			},
		});

		const smol = getRoleInfo("smol", settings);
		expect(smol).toMatchObject({ name: "My Smol", color: "success", hidden: true, section: "chat" });
		expect(acceptedIds("smol", settings)).toEqual(chatKinds);

		const custom = getRoleInfo("custom", settings);
		expect(custom).toMatchObject({ name: "My Custom Tag", color: "error", hidden: true, section: "chat" });
		expect(acceptedIds("custom", settings)).toEqual(chatKinds);

		const another = getRoleInfo("another", settings);
		expect(another.name).toBe("Another Tag");
		expect(another.color).toBeUndefined();

		const unknown = getRoleInfo("unknown-role", settings);
		expect(unknown).toMatchObject({ name: "unknown-role", color: "muted", section: "chat" });
		expect(acceptedIds("unknown-role", settings)).toEqual(chatKinds);
	});

	test("kind roles remain in the kind section when their presentation is overridden", () => {
		const settings = Settings.isolated({
			modelTags: {
				image: { name: "Pictures", color: "warning" },
			},
		});

		const info = getRoleInfo("image", settings);
		expect(info).toMatchObject({ name: "Pictures", color: "warning", section: "kind" });
		expect(acceptedIds("image", settings)).toEqual(["image"]);
	});
});
