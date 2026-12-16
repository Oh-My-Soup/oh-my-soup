import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { getFastembedCacheDir, refreshDirsFromEnv } from "@oh-my-soup/pi-utils/dirs";
import { defaultLocalModelInitializer, type LocalEmbeddingModel } from "../src/core/embeddings";
import { ensureEmbeddingModel, resolveFastembedModel } from "../src/core/fastembed-model-cache";
import { OnnxDecodeError } from "../src/core/onnx-reader";
import { writeEncoderFixture } from "./encoder-fixture";

const model = "fast-bge-small-en-v1.5";
const graphName = "model_optimized.onnx";
const prefix = "/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/main/";

async function vectors(encoder: LocalEmbeddingModel): Promise<number[][]> {
	const rows: number[][] = [];
	for await (const batch of encoder.embed(["red", "blue"])) rows.push(...batch);
	expect(rows).toHaveLength(2);
	for (const row of rows) {
		expect(row).toHaveLength(4);
		expect(Math.hypot(...row)).toBeCloseTo(1, 5);
	}
	return rows;
}

describe("native encoder model recovery", () => {
	const saved = new Map<string, string | undefined>();
	let cacheDir: string;
	let graph: string;
	let server: Bun.Server<undefined>;
	let requests: string[];
	let downloads: Map<string, () => Response | Promise<Response>>;

	beforeEach(async () => {
		cacheDir = await fs.mkdtemp(path.join(os.tmpdir(), "mnemopi-retry-"));
		const source = resolveFastembedModel(model, cacheDir)!;
		graph = await writeEncoderFixture(source.directory, graphName);
		const good = await fs.readFile(graph);
		requests = [];
		downloads = new Map([[graphName, () => new Response(good)]]);
		server = Bun.serve({
			hostname: "127.0.0.1",
			port: 0,
			fetch(request) {
				const { pathname } = new URL(request.url);
				requests.push(pathname);
				const serve = pathname.startsWith(prefix) && downloads.get(pathname.slice(prefix.length));
				return serve ? serve() : new Response(null, { status: 404 });
			},
		});
		const keys = ["HF_ENDPOINT", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "XDG_CACHE_HOME", "PI_CONFIG_DIR"];
		for (const key of keys) {
			saved.set(key, process.env[key]);
		}
		process.env.HF_ENDPOINT = server.url.origin;
		delete process.env.HF_HUB_OFFLINE;
		delete process.env.TRANSFORMERS_OFFLINE;
	});

	afterEach(async () => {
		server.stop(true);
		for (const [key, value] of saved) {
			if (value === undefined) delete process.env[key];
			else process.env[key] = value;
		}
		refreshDirsFromEnv();
		await fs.rm(cacheDir, { recursive: true, force: true });
	});

	test("replaces only the corrupt graph and restores the same embeddings", async () => {
		const expected = await vectors(await defaultLocalModelInitializer({ model, cacheDir }));
		await fs.writeFile(graph, "broken graph");

		const recovered = await defaultLocalModelInitializer({ model, cacheDir });

		expect(await vectors(recovered)).toEqual(expected);
		expect(requests).toEqual([prefix + graphName]);
	});

	test("uses the shared default cache for repair and offline loads", async () => {
		const home = spyOn(os, "homedir").mockReturnValue(cacheDir);
		try {
			delete process.env.XDG_CACHE_HOME;
			process.env.PI_CONFIG_DIR = ".oms";
			refreshDirsFromEnv();
			const root = getFastembedCacheDir();
			expect(root.startsWith(cacheDir + path.sep)).toBe(true);
			const { directory, modelPath } = resolveFastembedModel(model, root)!;
			await fs.cp(path.dirname(graph), directory, { recursive: true });
			await fs.writeFile(modelPath, "broken graph");
			const expected = await vectors(await defaultLocalModelInitializer({ model }));
			expect(requests).toEqual([prefix + graphName]);
			requests.length = 0;
			process.env.TRANSFORMERS_OFFLINE = "1";

			expect(await vectors(await defaultLocalModelInitializer({ model }))).toEqual(expected);
			await fs.rm(path.join(directory, "tokenizer.json"));
			await expect(defaultLocalModelInitializer({ model })).rejects.toThrow(/offline/i);
			expect(requests).toEqual([]);
		} finally {
			home.mockRestore();
		}
	});

	test("a graph removed during sidecar download is fetched once on retry", async () => {
		const sidecar = path.join(path.dirname(graph), "tokenizer.json");
		const tokenizer = await fs.readFile(sidecar);
		await fs.rm(sidecar);
		downloads.set("tokenizer.json", async () => {
			await fs.rm(graph);
			return new Response(tokenizer);
		});

		await vectors(await defaultLocalModelInitializer({ model, cacheDir }));
		expect(requests).toEqual([`${prefix}tokenizer.json`, prefix + graphName]);
	});

	test("a second corrupt graph surfaces the decode failure without looping", async () => {
		await fs.writeFile(graph, "broken graph");
		downloads.set(graphName, () => new Response("still corrupt"));

		await expect(defaultLocalModelInitializer({ model, cacheDir })).rejects.toThrow(OnnxDecodeError);
		expect(requests).toEqual([prefix + graphName]);
	});

	test("an empty download never becomes a cached graph or leaves a partial file", async () => {
		await fs.rm(graph);
		downloads.set(graphName, () => new Response(""));

		await expect(ensureEmbeddingModel(model, cacheDir)).rejects.toThrow(/incomplete download/i);
		expect(await Bun.file(graph).exists()).toBe(false);
		expect(await Bun.file(`${graph}.part`).exists()).toBe(false);
		expect(requests).toEqual([prefix + graphName]);
	});
});
