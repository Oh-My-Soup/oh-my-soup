import { afterEach, describe, expect, it, spyOn, vi } from "bun:test";
import { resolveModels, runTinyModelsCommand } from "@oh-my-soup/pi-coding-agent/cli/tiny-models-cli";
import { DEFAULT_TINY_TITLE_LOCAL_MODEL_KEY, TINY_LOCAL_MODELS } from "@oh-my-soup/pi-coding-agent/tiny/models";
import { tinyTitleClient } from "@oh-my-soup/pi-coding-agent/tiny/title-client";

afterEach(() => {
	vi.restoreAllMocks();
});

describe("tiny-models download model resolution", () => {
	it("prefetches the entire title and memory registry with `all`", () => {
		const all = resolveModels("all");
		expect(all).toEqual(TINY_LOCAL_MODELS.map(spec => spec.key));
		expect(all).toContain("qwen3-1.7b");
	});

	it("selects the default title model or just the requested local model", () => {
		expect(resolveModels(undefined)).toEqual([DEFAULT_TINY_TITLE_LOCAL_MODEL_KEY]);
		expect(resolveModels("qwen3-1.7b")).toEqual(["qwen3-1.7b"]);
	});

	it("rejects unknown models and lists the bulk and word-completion options", () => {
		expect(() => resolveModels("missing")).toThrow(/Unknown tiny local model: missing.*smollm, all/);
	});

	it("includes worker error details in JSON failures", async () => {
		const output: string[] = [];
		spyOn(process.stdout, "write").mockImplementation((chunk: string | Uint8Array) => {
			output.push(typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk));
			return true;
		});
		spyOn(tinyTitleClient, "downloadModel").mockResolvedValue({
			ok: false,
			error: "Error: missing checkpoint tensor\n    at worker",
		});

		await expect(
			runTinyModelsCommand({ action: "download", model: "lfm2.5-350m", flags: { json: true } }),
		).rejects.toThrow("One or more tiny title models failed to download");

		expect(JSON.parse(output.join(""))).toEqual({
			results: [{ model: "lfm2.5-350m", ok: false, error: "Error: missing checkpoint tensor\n    at worker" }],
		});
	});

	it("includes worker error details in text failures", async () => {
		const output: string[] = [];
		const isTtyDescriptor = Object.getOwnPropertyDescriptor(process.stdout, "isTTY");
		Object.defineProperty(process.stdout, "isTTY", { configurable: true, value: false });
		spyOn(process.stdout, "write").mockImplementation((chunk: string | Uint8Array) => {
			output.push(typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk));
			return true;
		});
		spyOn(tinyTitleClient, "downloadModel").mockResolvedValue({
			ok: false,
			error: "Error: missing checkpoint tensor\n    at worker",
		});

		try {
			await expect(runTinyModelsCommand({ action: "download", model: "lfm2.5-350m", flags: {} })).rejects.toThrow(
				"One or more tiny title models failed to download",
			);
		} finally {
			if (isTtyDescriptor) Object.defineProperty(process.stdout, "isTTY", isTtyDescriptor);
			else Reflect.deleteProperty(process.stdout, "isTTY");
		}

		expect(output.join("")).toContain("Failed to download LFM2.5 350M: missing checkpoint tensor.");
		expect(output.join("")).not.toContain("at worker");
	});

	it("shows per-file progress and multiline initialization diagnostics in the terminal", async () => {
		const output: string[] = [];
		const isTtyDescriptor = Object.getOwnPropertyDescriptor(process.stdout, "isTTY");
		Object.defineProperty(process.stdout, "isTTY", { configurable: true, value: true });
		spyOn(process.stdout, "write").mockImplementation((chunk: string | Uint8Array) => {
			output.push(typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk));
			return true;
		});
		spyOn(tinyTitleClient, "downloadModel").mockImplementation(async (_key, options) => {
			const modelKey = "lfm2.5-350m";
			options?.onProgress?.({ modelKey, status: "progress", file: "config.json", progress: 100 });
			options?.onProgress?.({ modelKey, status: "progress", file: "model.safetensors", progress: 25 });
			return {
				ok: false,
				error: "Error: Vulkan initialization failed\n  PI_TINY_DEVICE=vulkan\n  Slang compiler not found\n    at worker",
			};
		});

		try {
			await expect(runTinyModelsCommand({ action: "download", model: "lfm2.5-350m", flags: {} })).rejects.toThrow(
				"One or more tiny title models failed to download",
			);
		} finally {
			if (isTtyDescriptor) Object.defineProperty(process.stdout, "isTTY", isTtyDescriptor);
			else Reflect.deleteProperty(process.stdout, "isTTY");
		}

		const text = output.join("");
		expect(text).toContain("100% config.json");
		expect(text).toContain("25% model.safetensors");
		expect(text).toContain("LFM2.5 350M failed: Vulkan initialization failed");
		expect(text).toContain("PI_TINY_DEVICE=vulkan");
		expect(text).toContain("Slang compiler not found");
		expect(text).not.toContain("at worker");
	});
});
