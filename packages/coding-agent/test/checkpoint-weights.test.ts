import { afterEach, beforeEach, describe, expect, it, vi } from "bun:test";
import * as fs from "node:fs";
import { loadCheckpoint, modelFile, type ModelProgress } from "@oh-my-soup/pi-coding-agent/inference/checkpoint";
import * as utils from "@oh-my-soup/pi-utils";

const REPO = "fixture/weights";
const MODEL = "model.safetensors";
const INDEX = `${MODEL}.index.json`;
const envKeys = ["HF_ENDPOINT", "HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"] as const;
let cache: utils.TempDir;
let env: Record<string, string | undefined>;

beforeEach(async () => {
	cache = await utils.TempDir.create("@oms-checkpoint-");
	vi.spyOn(utils, "getTinyModelsCacheDir").mockReturnValue(cache.absolute());
	env = Object.fromEntries(envKeys.map(key => [key, process.env[key]]));
	process.env.HF_HUB_OFFLINE = "1";
	delete process.env.HF_TOKEN;
	delete process.env.TRANSFORMERS_OFFLINE;
});

afterEach(async () => {
	vi.restoreAllMocks();
	for (const key of envKeys) {
		const value = env[key];
		if (value === undefined) delete process.env[key];
		else process.env[key] = value;
	}
	await cache.remove();
});

function tensor(dtype: string, shape: number[], start: number, end: number) {
	return { dtype, shape, data_offsets: [start, end] };
}

function safetensors(header: unknown, data: number[] = []) {
	const json = new TextEncoder().encode(JSON.stringify(header));
	const bytes = new Uint8Array(8 + json.length + data.length);
	new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
	bytes.set(json, 8);
	bytes.set(data, 8 + json.length);
	return bytes;
}

function hub(fetch: (request: Request) => Response) {
	const server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch });
	process.env.HF_ENDPOINT = `${server.url.href}mirror/`;
	delete process.env.HF_HUB_OFFLINE;
	return server;
}

describe("checkpoint weights", () => {
	it("decodes unsorted, unaligned binary16, bfloat16 and float32 weights into independent writable arrays", async () => {
		const voice = "voices/af_heart.safetensors";
		const bytes = safetensors(
			{
				__metadata__: { format: "pt" },
				bias: tensor("F32", [], 22, 26),
				bf: tensor("BF16", [5], 12, 22),
				empty: tensor("F32", [2, 0], 12, 12),
				half: tensor("F16", [2, 3], 0, 12),
			},
			[
				0x00, 0x3e, 0x00, 0xc0, 0x01, 0x00, 0x00, 0x80, 0x00, 0x7c, 0x01, 0x7e, 0xc0, 0x3f, 0x20, 0xc0, 0x01, 0x00,
				0x80, 0xff, 0xc1, 0x7f, 0x00, 0x00, 0x48, 0xc1,
			],
		);
		await Bun.write(cache.join(REPO, voice), bytes);
		const weights = await loadCheckpoint(REPO, undefined, voice);
		expect(weights.has("half")).toBe(true);
		expect(weights.has("__metadata__")).toBe(false);
		expect(weights.shape("half")).toEqual([2, 3]);
		const half = weights.get("half", [2, 3]);
		expect([...half]).toEqual([1.5, -2, 2 ** -24, -0, Infinity, NaN]);
		expect([...weights.get("bf")]).toEqual([1.5, -2.5, 2 ** -133, -Infinity, NaN]);
		expect([...weights.get("bias", [])]).toEqual([-12.5]);
		expect(weights.get("empty").length).toBe(0);
		half.fill(42);
		expect(weights.get("half")[0]).toBe(1.5);
		expect(() => weights.get("half", [3, 2])).toThrow(/shape/);
		expect(() => weights.get("bias", [1])).toThrow(/shape/);
		expect(() => weights.shape("missing")).toThrow(/missing/i);
	});

	it("reads just the requested tensor past a 2 GiB payload without materializing the prefix", async () => {
		const offset = 2 ** 31;
		const header = safetensors({
			prefix: tensor("BF16", [offset / 2], 0, offset),
			tail: tensor("F32", [1], offset, offset + 4),
		});
		const file = cache.join(REPO, MODEL);
		await Bun.write(file, header);
		// Extending without writing the gap lets filesystems use a sparse file.
		await fs.promises.truncate(file, header.length + offset + 4);
		const weights = await loadCheckpoint(REPO);
		expect([...weights.get("tail")]).toEqual([0]);
	});

	it("rejects short reads if a cached file is truncated after loading the header", async () => {
		const file = cache.join(REPO, MODEL);
		const bytes = safetensors({ x: tensor("F32", [1], 0, 4) }, [0, 0, 128, 63]);
		await Bun.write(file, bytes);
		const weights = await loadCheckpoint(REPO);
		await fs.promises.truncate(file, bytes.length - 1);
		expect(() => weights.get("x")).toThrow(/truncated/i);
	});

	it.each([
		["non-floating dtype", { x: tensor("U16", [2], 0, 4) }, /dtype/],
		["fractional dimension", { x: tensor("F32", [0.5, 2], 0, 4) }, /shape/],
		["negative dimensions", { x: tensor("F32", [-1, -1], 0, 4) }, /shape/],
		["overflowing product", { x: tensor("F32", [2 ** 51, 2], 0, 4) }, /shape/],
		["fractional offsets", { x: tensor("F16", [1], 0.5, 2.5) }, /offsets/],
		["wrong byte count", { x: tensor("F32", [2], 0, 4) }, /byte range/],
		["out-of-bounds end", { x: tensor("F32", [2], 0, 8) }, /byte range/],
		["hole", { x: tensor("F16", [1], 2, 4) }, /layout/],
		["overlap", { x: tensor("F32", [1], 0, 4), y: tensor("F16", [1], 2, 4) }, /layout/],
		["trailing data", { x: tensor("F16", [1], 0, 2) }, /unindexed/i],
	] as const)("rejects %s before exposing any weights", async (_reason, header, error) => {
		await Bun.write(cache.join(REPO, MODEL), safetensors(header, [0, 0, 0, 0]));
		await expect(loadCheckpoint(REPO)).rejects.toThrow(error);
	});

	it("bounds the 64-bit header length before asking for its bytes", async () => {
		const bytes = new Uint8Array(8).fill(255);
		await Bun.write(cache.join(REPO, MODEL), bytes);
		await expect(loadCheckpoint(REPO)).rejects.toThrow(/header length/);
	});
});

describe("checkpoint cache", () => {
	it("falls back on a missing default file, publishes each referenced shard once and reopens offline", async () => {
		const paths: string[] = [];
		const root = `/mirror/${REPO}/resolve/main/`;
		const a = "part-1.safetensors";
		const b = "parts/part-2.safetensors";
		using _server = hub(request => {
			const url = new URL(request.url);
			paths.push(url.pathname);
			switch (url.pathname) {
				case root + INDEX:
					return Response.json({ weight_map: { x: a, y: b, z: a } });
				case root + a:
					return new Response(
						safetensors({ x: tensor("F16", [], 0, 2), z: tensor("F16", [], 2, 4) }, [0, 60, 0, 64]),
					);
				case root + b:
					return new Response(safetensors({ y: tensor("BF16", [], 0, 2) }, [64, 64]));
				default:
					return new Response(null, { status: 404 });
			}
		});
		const completed: string[] = [];
		const transferred: string[] = [];
		const progress: ModelProgress = event => {
			if (!event.file) return;
			if (event.status === "progress" && event.loaded && event.loaded === event.total) {
				expect(fs.existsSync(cache.join(REPO, event.file))).toBe(false);
				transferred.push(event.file);
			}
			if (event.status === "done") completed.push(event.file);
		};
		const weights = await loadCheckpoint(REPO, progress);
		expect([weights.get("x")[0], weights.get("y")[0], weights.get("z")[0]]).toEqual([1, 3, 2]);
		expect(paths).toEqual([MODEL, INDEX, a, b].map(name => root + name));
		expect(transferred).toEqual([INDEX, a, b]);
		expect(completed).toEqual([INDEX, a, b]);
		process.env.HF_HUB_OFFLINE = "1";
		expect(await modelFile(REPO, b)).toBe(cache.join(REPO, b));
		expect((await loadCheckpoint(REPO)).get("z")[0]).toBe(2);
	});

	it("does not hide access failures behind an index lookup or publish a partial response", async () => {
		const requests: string[] = [];
		using _server = hub(request => {
			requests.push(new URL(request.url).pathname);
			return new Response("unusable", { status: requests.length === 1 ? 403 : 206 });
		});
		await expect(loadCheckpoint(REPO)).rejects.toThrow(/403/);
		await expect(modelFile(REPO, MODEL)).rejects.toThrow(/206/);
		expect(requests).toHaveLength(2);
		expect(await Bun.file(cache.join(REPO, MODEL)).exists()).toBe(false);
	});

	it("rejects paths outside the repository, including encoded and Windows separators", async () => {
		await expect(modelFile("../other", MODEL)).rejects.toThrow(/path/);
		await expect(modelFile(REPO, "C:\\escape")).rejects.toThrow(/path/);
		await expect(modelFile(REPO, "%2e%2e%2fsecret")).rejects.toThrow(/path/);
		await Bun.write(cache.join(REPO, INDEX), JSON.stringify({ weight_map: { x: "../outside.safetensors" } }));
		await expect(loadCheckpoint(REPO)).rejects.toThrow(/path/);
	});

	it("rejects a shard that omits an indexed weight", async () => {
		const shard = "shard.safetensors";
		await Bun.write(cache.join(REPO, INDEX), JSON.stringify({ weight_map: { x: shard, y: shard } }));
		await Bun.write(cache.join(REPO, shard), safetensors({ x: tensor("F16", [], 0, 2) }, [0, 60]));
		await expect(loadCheckpoint(REPO)).rejects.toThrow(/missing indexed/i);
	});
});
