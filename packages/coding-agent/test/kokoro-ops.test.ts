import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import type { Checkpoint } from "../src/inference/checkpoint";
import { LinearEngine } from "../src/inference/linear";
import { adaIn, adainBlock, conv } from "../src/tts/kokoro-ops";

type Tensor = [shape: number[], values: number[] | Float32Array];

function checkpoint(tensors: Record<string, Tensor>): Checkpoint {
	return {
		has: name => Object.hasOwn(tensors, name),
		shape: name => tensors[name][0],
		get(name, expected) {
			const [shape, values] = tensors[name];
			if (expected && shape.join() !== expected.join()) throw new Error(`Invalid shape for ${name}`);
			expect(values.length).toBe(shape.reduce((a, b) => a * b, 1));
			return new Float32Array(values);
		},
	};
}

describe("Kokoro time-major operators", () => {
	let engine: LinearEngine;
	beforeEach(() => {
		engine = new LinearEngine("cpu", "fp32");
	});
	afterEach(() => engine.close());

	it("normalizes OIK filters before a strided, dilated cross-correlation", () => {
		const weights = checkpoint({
			"c.weight_v": [
				[2, 2, 3],
				[0, 3, 0, 4, 0, 0, 0, 0, 4, 0, -3, 0],
			],
			"c.weight_g": [
				[2, 1, 1],
				[10, 5],
			],
			"c.bias": [[2], [1, -1]],
		});
		const project = conv(weights, engine, "c", { stride: 2, dilation: 2 });
		engine.prepare();
		const input = Float32Array.of(1, 10, 2, 20, 3, 30, 4, 40, 5, 50);
		const out = new Float32Array(6).fill(100);
		expect(project(input, out)).toBe(out);
		expect([...out]).toEqual([7, -19, 99, -71, 271, -151]);
	});

	it("normalizes transposed IOK filters per input, adding bias once after overlap", () => {
		const weights = checkpoint({
			"c.weight_v": [
				[2, 1, 3],
				[3, 0, 4, 0, 5, 0],
			],
			"c.weight_g": [
				[2, 1, 1],
				[10, 5],
			],
			"c.bias": [[1], [1]],
		});
		const up = conv(weights, engine, "c", { stride: 2, padding: 1, transpose: true, outputPadding: 1 });
		engine.prepare();
		const out = new Float32Array(4).fill(100);
		expect([...up(Float32Array.of(1, 2, 3, 4), out)]).toEqual([11, 27, 21, 25]);
	});

	it("keeps depthwise channels independent and computes the final output padding sample", () => {
		const weights = checkpoint({
			"pool.weight": [
				[2, 1, 3],
				[1, 2, 3, 4, 5, 6],
			],
			"pool.bias": [[2], [-1, 1]],
		});
		const down = conv(weights, engine, "pool", { groups: 2 });
		const up = conv(weights, engine, "pool", { groups: 2, stride: 2, transpose: true, outputPadding: 1 });
		engine.prepare();
		const x = Float32Array.of(1, 10, 2, 20);
		expect([...down(x)]).toEqual([7, 171, 4, 141]);
		expect([...up(x)]).toEqual([1, 51, 4, 141, 3, 101, 5, 121]);
		expect([...down(x, x)]).toEqual([7, 171, 4, 141]);
	});

	it("projects non-depthwise groups without mixing contiguous channel ranges", () => {
		const weights = checkpoint({
			"g.weight": [
				[2, 2, 1],
				[1, 2, -1, 1],
			],
		});
		const forward = conv(weights, engine, "g", { groups: 2 });
		const transpose = conv(weights, engine, "g", { groups: 2, transpose: true });
		engine.prepare();
		const y = forward(Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8));
		expect([...y]).toEqual([5, 1, 17, 1]);
		expect([...transpose(y)]).toEqual([5, 10, -1, 1, 17, 34, -1, 1]);
	});

	it("projects style to gamma then beta and normalizes each channel over time", () => {
		const fc = new Float32Array(4 * 128);
		fc[127] = 2;
		fc[256] = -1;
		const weights = checkpoint({
			"norm.fc.weight": [[4, 128], fc],
			"norm.fc.bias": [[4], [0, -1, 0, 7]],
		});
		const apply = adaIn(weights, engine, "norm");
		engine.prepare();
		const style = new Float32Array(128);
		style[0] = 3;
		style[127] = 0.5;
		const x = Float32Array.of(1, 11, 3, 17);
		const y = apply(x, style);
		expect(y[0]).toBeCloseTo(-3 - 2 / Math.sqrt(1.00001), 5);
		expect(y[2]).toBeCloseTo(-3 + 2 / Math.sqrt(1.00001), 5);
		expect([y[1], y[3]]).toEqual([7, 7]);
		expect([...x]).toEqual([1, 11, 3, 17]);
		expect([...apply(Float32Array.of(2, 7, 2, 7), style.fill(0))]).toEqual([0, 7, 0, 7]);
		expect(() => apply(x, new Float32Array(256))).toThrow(/style/);
	});

	it("combines the leaky AdaIN residual and nearest-neighbor projected shortcut", () => {
		const weights = checkpoint({
			"b.norm1.fc.weight": [[4, 128], new Float32Array(512)],
			"b.norm1.fc.bias": [[4], [0, 0, 0, 0]],
			"b.norm2.fc.weight": [[2, 128], new Float32Array(256)],
			"b.norm2.fc.bias": [[2], [0, 0]],
			"b.pool.weight": [
				[2, 1, 3],
				[0, 1, 1, 0, 1, 1],
			],
			"b.conv1.weight": [
				[1, 2, 3],
				[0, 1, 0, 0, 0, 0],
			],
			"b.conv2.weight": [
				[1, 1, 3],
				[0, 2, 0],
			],
			"b.conv1x1.weight": [
				[1, 2, 1],
				[2, -1],
			],
		});
		const apply = adainBlock(weights, engine, "b", true);
		engine.prepare();
		const y = apply(Float32Array.of(1, 10, 3, 10), new Float32Array(128));
		const deviation = 0.6 / Math.sqrt(1.00001);
		const b = deviation / Math.sqrt(deviation ** 2 + 1e-5);
		expect(y.length).toBe(4);
		for (let i = 0; i < 4; i++) expect(y[i]).toBeCloseTo((i < 2 ? -8 - 0.4 * b : -4 + 2 * b) * Math.SQRT1_2, 5);
	});

	it("rejects inconsistent geometry, parameter shapes, input and output frames", () => {
		const weights = checkpoint({
			"c.weight": [
				[3, 2, 1],
				[1, 2, 3, 4, 5, 6],
			],
			"bad.weight": [
				[2, 1, 1],
				[1, 2],
			],
			"bad.bias": [[1], [0]],
		});
		expect(() => conv(weights, engine, "bad")).toThrow(/bad.bias/);
		expect(() => conv(weights, engine, "c", { groups: 2 })).toThrow(/groups/);
		expect(() => conv(weights, engine, "c", { stride: 0 })).toThrow(/stride/);
		expect(() => conv(weights, engine, "c", { dilation: 1.5 })).toThrow(/dilation/);
		expect(() => conv(weights, engine, "c", { padding: -1 })).toThrow(/padding/);
		expect(() => conv(weights, engine, "c", { outputPadding: 1 })).toThrow(/outputPadding/);
		expect(() => conv(weights, engine, "c", { transpose: true, stride: 2, outputPadding: 2 })).toThrow(
			/outputPadding/,
		);
		const apply = conv(weights, engine, "c");
		engine.prepare();
		expect(() => apply(Float32Array.of(1, 2, 3))).toThrow(/channels/);
		expect(() => apply(Float32Array.of(1, 2), new Float32Array(2))).toThrow(/output size/);
	});
});
