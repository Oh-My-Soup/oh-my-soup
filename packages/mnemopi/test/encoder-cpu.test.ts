import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { openCpuEncoder } from "../src/core/encoder-cpu";
import { writeEncoderFixture } from "./encoder-fixture";

// Independent FP64 matrix reference, splitting heads before QKᵀ and integrating
// the standard normal for GELU. Tolerate FP32 storage and the shader's GELU approximation.
const cases = [
	{
		name: "BGE CLS",
		model: "bert",
		activation: "FastGelu",
		pooling: "cls",
		expected: [
			[-0.143157566, -0.129159221, -0.757440176, 0.623785369],
			[-0.193889025, -0.099756921, -0.748753767, 0.625957985],
			[0.103663842, -0.199981589, -0.799774214, 0.556437218],
		],
	},
	{
		name: "MiniLM mean",
		model: "bert",
		activation: "Gelu",
		pooling: "mean",
		expected: [
			[0.145650497, -0.00437987, -0.893234478, 0.425322133],
			[0.103179951, 0.063866652, -0.906927035, 0.403433145],
			[0.144645903, 0.060744949, -0.909802426, 0.384248825],
		],
	},
	{
		name: "E5 mean with XLM-R position offset",
		model: "xlm-roberta",
		activation: "Gelu",
		pooling: "mean",
		expected: [
			[0.0844303, 0.159855069, -0.919491559, 0.349074713],
			[0.151866133, 0.150520843, -0.923092603, 0.319656377],
			[0.102945179, 0.190995082, -0.924089298, 0.31461427],
		],
	},
] as const;

describe("openCpuEncoder", () => {
	let directory: string;
	beforeEach(async () => {
		directory = await fs.mkdtemp(path.join(os.tmpdir(), "mnemopi-encoder-"));
	});
	afterEach(async () => {
		await fs.rm(directory, { recursive: true, force: true });
	});

	for (const { name, model, activation, pooling, expected } of cases) {
		it(`matches normalized ${name} vectors across uneven batches`, async () => {
			const modelPath = await writeEncoderFixture(directory, "model.onnx", activation, model);
			const encoder = await openCpuEncoder(modelPath, pooling);
			// Four, three, and six tokens including CLS/SEP. Right truncation must keep SEP.
			const texts = ["RED blue", "red", "blue red red blue red"];
			const batches: number[][][] = [];
			for await (const batch of encoder.embed(texts, 2)) batches.push(batch);
			expect(batches.map(batch => batch.length)).toEqual([2, 1]);
			const vectors = batches.flat();
			for (const [i, vector] of vectors.entries()) {
				expect(vector).toHaveLength(4);
				expect(Math.hypot(...vector)).toBeCloseTo(1, 6);
				for (const [j, value] of vector.entries()) expect(value).toBeCloseTo(expected[i][j], 5);
			}
		});
	}
});
