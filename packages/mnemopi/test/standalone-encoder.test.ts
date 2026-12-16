import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { logger } from "@oh-my-soup/pi-utils";
import {
	cpuLocalModelInitializer,
	defaultLocalModelInitializer,
	type LocalEmbeddingModel,
} from "../src/core/embeddings";
import { resolveFastembedModel } from "../src/core/fastembed-model-cache";
import { writeEncoderFixture } from "./encoder-fixture";

async function vectors(encoder: LocalEmbeddingModel): Promise<number[][]> {
	const rows: number[][] = [];
	try {
		for await (const batch of encoder.embed(["red", "blue"], 1)) rows.push(...batch);
		return rows;
	} finally {
		await encoder.close?.();
	}
}

describe("standalone local encoder selection", () => {
	const model = "fast-all-MiniLM-L6-v2";
	const saved = new Map<string, string | undefined>();
	let cacheDir: string;
	let graph: string;

	beforeEach(async () => {
		for (const key of ["MNEMOPI_EMBEDDING_BACKEND", "SLANG_DIR", "HF_HUB_OFFLINE"]) {
			saved.set(key, process.env[key]);
		}
		delete process.env.MNEMOPI_EMBEDDING_BACKEND;
		process.env.HF_HUB_OFFLINE = "1";
		cacheDir = await fs.mkdtemp(path.join(os.tmpdir(), "mnemopi-standalone-"));
		process.env.SLANG_DIR = cacheDir;
		const source = resolveFastembedModel(model, cacheDir)!;
		graph = await writeEncoderFixture(source.directory, path.basename(source.modelPath));
	});

	afterEach(async () => {
		for (const [key, value] of saved) {
			if (value === undefined) delete process.env[key];
			else process.env[key] = value;
		}
		await fs.rm(cacheDir, { recursive: true, force: true });
	});

	async function installBrokenCompiler() {
		// Discovery succeeds, but no machine can load this as a Slang compiler.
		const ext = process.platform === "darwin" ? "dylib" : "so";
		const library = process.platform === "win32" ? "bin/slang-compiler.dll" : `lib/libslang-compiler.${ext}`;
		await Bun.write(path.join(cacheDir, library), "invalid library");
	}

	test("default mode falls back after actual Vulkan startup failure; CPU selection skips startup", async () => {
		await installBrokenCompiler();
		const options = { model, cacheDir } as const;
		const warnings = spyOn(logger, "warn");
		try {
			const automatic = await vectors(await defaultLocalModelInitializer(options));
			expect(warnings).toHaveBeenCalledWith(
				"mnemopi: Slang init failed; using CPU",
				expect.objectContaining({ model, error: expect.stringContaining("Vulkan") }),
			);
			expect(automatic).toHaveLength(2);
			expect(automatic[0]).not.toEqual(automatic[1]);
			warnings.mockClear();
			process.env.MNEMOPI_EMBEDDING_BACKEND = "cpu";
			expect(await vectors(await defaultLocalModelInitializer(options))).toEqual(automatic);
			process.env.MNEMOPI_EMBEDDING_BACKEND = "slang";
			expect(await vectors(await cpuLocalModelInitializer(options))).toEqual(automatic);
			expect(warnings).not.toHaveBeenCalled();
			await expect(defaultLocalModelInitializer(options)).rejects.toThrow(/Vulkan/);
		} finally {
			warnings.mockRestore();
		}
	});

	test("a missing compiler selects CPU in auto mode and fails in slang mode", async () => {
		process.env.MNEMOPI_EMBEDDING_BACKEND = "auto";
		expect(await vectors(await defaultLocalModelInitializer({ model, cacheDir }))).toHaveLength(2);
		process.env.MNEMOPI_EMBEDDING_BACKEND = "slang";
		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(/SLANG_DIR/);
	});

	test("required Slang still quarantines a corrupt graph before attempting device setup", async () => {
		await installBrokenCompiler();
		process.env.MNEMOPI_EMBEDDING_BACKEND = "slang";
		await fs.writeFile(graph, "broken graph");
		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(/offline/i);
		const files = await fs.readdir(path.dirname(graph));
		expect(files.filter(name => name.startsWith(`${path.basename(graph)}.corrupt-`))).toHaveLength(1);
	});

	test("rejects OMS-only and unknown backends", async () => {
		process.env.MNEMOPI_EMBEDDING_BACKEND = "dx12";
		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(/dx12 requires the OMS host/);
		process.env.MNEMOPI_EMBEDDING_BACKEND = "other";
		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(
			/Unknown MNEMOPI_EMBEDDING_BACKEND/,
		);
	});
});
