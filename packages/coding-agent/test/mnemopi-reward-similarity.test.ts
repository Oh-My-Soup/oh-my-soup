import { describe, expect, it } from "bun:test";
import * as runtime from "@oh-my-soup/pi-mnemopi";
import { getMnemopiRuntimeOptions, withMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { rewardSimilarity } from "../src/mnemopi/reward-similarity";
import type { Encoder } from "../src/mnemopi/semantic";

const lesson = "Release every file handle even when processing fails.";
const unrelated = "Resolve aliases before comparing directory names.";
const replacement = "finally { await fd.close(); }";
const original = "return parseChunk(data);";
const signal = new AbortController().signal;

function fixture(options: runtime.MnemopiOptions = {}, encode?: Encoder["embed"]) {
	const memory = new runtime.Mnemopi({
		dbPath: ":memory:",
		reconcile: false,
		noEmbeddings: false,
		embeddingModel: "local-model",
		...options,
	});
	const batches: string[][] = [];
	const rows = new Map<string, number[]>([
		[lesson, [1, 0]],
		[unrelated, [0, 1]],
		[replacement, [0.98, 0.2]],
		[original, [0, 1]],
	]);
	const match = rewardSimilarity(memory, {
		currentEmbeddingModel: runtime.currentEmbeddingModel,
		embeddingsDisabled: runtime.embeddingsDisabled,
		isApiModel: model => model !== "local-model",
		cosineSimilarity: runtime.cosineSimilarity,
		async embed(texts) {
			batches.push([...texts]);
			if (encode) return encode(texts);
			return texts.map(text => new Float32Array(rows.get(text) ?? []));
		},
	});
	return {
		match,
		batches,
		rows,
		[Symbol.dispose]() {
			memory.close();
		},
	};
}

describe("local reward similarity", () => {
	it("credits a paraphrase from separated edits, excluding unchanged lines and reusing cached vectors", async () => {
		using f = fixture();
		const context = "const dir = realpathSync(alias);";
		const before = `${original}\n${context}\nwriteBuffer(data);`;
		const after = `try { parseChunk(data); }\n${context}\n${replacement} // guard cleanup`;
		const added = `try { parseChunk(data); }\n${replacement}`;
		const removed = `${original}\nwriteBuffer(data);`;
		f.rows.set(added, [0.96, 0.28]);
		f.rows.set(removed, [0, 1]);
		expect(await f.match(before, after, [unrelated, lesson], signal)).toBe(1);
		expect(await f.match("", replacement, [lesson, unrelated], signal)).toBe(0);
		expect(f.batches).toHaveLength(2);
		expect(new Set(f.batches[0])).toEqual(new Set([added, removed, unrelated, lesson]));
		expect(f.batches[1]).toEqual([replacement]);
	});

	it("does not infer adoption from unchanged, moved, deleted, formatted or commented code", async () => {
		using f = fixture();
		const before = `${original}\n${replacement}`;
		for (const after of [
			before,
			`${replacement}\n${original}`,
			original,
			`${original}\nfinally {\n await fd.close();\n}`,
			`${before} // ${lesson}\n/*\n${replacement}\n*/\n# ${lesson}`,
			`${before}\n"""Example:\n${replacement}\n"""`,
		]) {
			expect(await f.match(before, after, [lesson], signal)).toBeUndefined();
		}
		expect(f.batches).toHaveLength(0);
	});

	it("rejects ties, near ties, weak affinity and code already expressing the same lesson", async () => {
		using f = fixture();
		const tied = "Do not leak the descriptor.";
		const close = "Flush and close files before returning.";
		const weak = "Consider file sizes.";
		const prior = "using resource = await openFile();";
		f.rows.set(tied, [1, 0]);
		f.rows.set(close, [0.92, 0.39]);
		f.rows.set(weak, [0.5, 0.866]);
		f.rows.set(prior, [0.95, 0.31]);
		expect(await f.match(original, replacement, [lesson, tied], signal)).toBeUndefined();
		expect(await f.match(original, replacement, [close, lesson], signal)).toBeUndefined();
		expect(await f.match(original, replacement, [weak], signal)).toBeUndefined();
		expect(await f.match(prior, replacement, [lesson], signal)).toBeUndefined();
	});

	it("never submits a batch to disabled, forbidden, custom or API encoders", async () => {
		const policies: runtime.MnemopiOptions[] = [
			{ noEmbeddings: true },
			{ embeddings: { allowLocal: () => false } },
			{ embeddingApiUrl: "https://example.invalid" },
			{ embeddingModel: "remote-model" },
			{
				embeddings: {
					async *provider() {
						yield [[1, 0]];
					},
				},
			},
		];
		for (const policy of policies) {
			using f = fixture(policy);
			expect(await f.match(original, replacement, [lesson], signal)).toBeUndefined();
			expect(f.batches).toHaveLength(0);
		}
	});

	it("forbids remote fallback and cold model loads without affecting the enclosing bank", async () => {
		let remote: boolean | undefined;
		let load: boolean | undefined;
		using f = fixture({}, async texts => {
			const options = getMnemopiRuntimeOptions()?.embeddings;
			remote = options?.allowRemote?.("https://example.invalid");
			load = options?.allowLocalLoad?.();
			return texts.map(() => new Float32Array([1, 0]));
		});
		const outer = { embeddings: { model: "remote-model", allowRemote: () => true, allowLocalLoad: () => true } };
		await withMnemopiRuntimeOptions(outer, async () => {
			expect(await f.match("", replacement, [lesson], signal)).toBe(0);
			expect(getMnemopiRuntimeOptions()).toBe(outer);
		});
		expect(remote).toBe(false);
		expect(load).toBe(false);
	});

	it("keeps secrets, oversized changes and cancelled work out of the encoder", async () => {
		using f = fixture();
		const secret = "ghp_abcdefghijklmnopqrst";
		expect(await f.match("", `send(${secret});`, [lesson], signal)).toBeUndefined();
		expect(await f.match("", replacement, [lesson, secret], signal)).toBeUndefined();
		expect(await f.match("", `send(${"x".repeat(2048)});`, [lesson], signal)).toBeUndefined();
		expect(await f.match("", replacement, [lesson], AbortSignal.abort())).toBeUndefined();
		expect(f.batches).toHaveLength(0);
	});

	it("abstains without caching failures, malformed vectors or an interrupted batch", async () => {
		const controller = new AbortController();
		let call = 0;
		using f = fixture({}, async texts => {
			if (++call === 1) throw new Error("worker stopped");
			if (call === 2) return texts.map(() => new Float32Array([NaN, 1]));
			if (call === 3) controller.abort();
			return texts.map(() => new Float32Array([1, 0]));
		});
		for (let i = 0; i < 3; i++) expect(await f.match("", replacement, [lesson], controller.signal)).toBeUndefined();
		expect(await f.match("", replacement, [lesson], signal)).toBe(0);
		expect(call).toBe(4);
	});
});
