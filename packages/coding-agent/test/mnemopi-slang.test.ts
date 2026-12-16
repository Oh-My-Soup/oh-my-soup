import { expect, it, spyOn } from "bun:test";
import { isFastembedModelCached } from "@oh-my-soup/pi-mnemopi/core/fastembed-model-cache";
import * as sdk from "@oh-my-soup/pi-mnemopi/core/slang-path";
import { cosineSimilarity } from "@oh-my-soup/pi-mnemopi/core/vector-math";
import { MnemopiEmbedClient } from "../src/mnemopi/embed-client";

// Opt in with a cached BGE base model and a working Slang GPU. The worker must
// not depend on its own PATH: the compiled CLI can see a different SDK search path.
const cache = process.env.OMS_TEST_BGE_CACHE;
it.skipIf(!cache || process.env.MNEMOPI_EMBEDDING_BACKEND !== "slang")(
	"keeps GPU semantic ranking when only the parent can find the compiler",
	async () => {
		const model = "fast-bge-base-en-v1.5";
		if (!(await isFastembedModelCached(model, cache!))) throw new Error("Missing cached BGE base model");
		const library = sdk.slangLibraryPath();
		if (!library) throw new Error("Slang SDK required");
		const previous = process.env.SLANG_DIR;
		const parent = spyOn(sdk, "slangLibraryPath").mockReturnValue(library);
		const client = new MnemopiEmbedClient();
		try {
			process.env.SLANG_DIR = import.meta.path;
			const encoder = await client.initialize(model, cache);
			if (!encoder) throw new Error("No GPU encoder");
			for (let run = 0; run < 2; run++) {
				const vectors: Float32Array[] = [];
				for await (const batch of encoder.embed([
					"A cat is sleeping by a window.",
					"A kitten naps next to the glass.",
					"Database query optimizations reduce latency.",
				])) {
					for (const row of batch) vectors.push(new Float32Array(row));
				}
				const [query, related, unrelated] = vectors;
				expect(query.length).toBe(768);
				expect(cosineSimilarity(query, related)).toBeGreaterThan(cosineSimilarity(query, unrelated));
				// The cached wrapper must reinitialize a replacement thread on its next embed.
				await client.terminate();
			}
		} finally {
			parent.mockRestore();
			if (previous === undefined) delete process.env.SLANG_DIR;
			else process.env.SLANG_DIR = previous;
			await client.terminate();
		}
	},
	60_000,
);
