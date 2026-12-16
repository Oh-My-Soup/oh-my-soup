import { expect, it } from "bun:test";
import { linear } from "../src/stt/vulkan/common";
import { openSpeechCpu } from "../src/stt/vulkan/cpu";

// Same three-word header and unpadded byte rows as SpeechWeights.finish().
class PackedWeights {
	readonly words = new Uint32Array(32769).subarray(1);
	#next = 0;

	add(data: Int8Array | Uint8Array | Float32Array, scale = 1, zero = 0): number {
		const base = this.#next;
		const { buffer, byteOffset } = this.words;
		new Float32Array(buffer, byteOffset)[base] = scale;
		this.words[base + 1] = zero;
		this.words[base + 2] = data instanceof Float32Array ? 1 : data instanceof Int8Array ? 3 : 2;
		new Uint8Array(buffer, byteOffset + (base + 3) * 4).set(
			new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
		);
		this.#next += 3 + Math.ceil(data.byteLength / 4);
		return base;
	}
}

it("preserves unaligned quantized output columns for live pairs and batched projections in both layouts", () => {
	const weights = new PackedWeights();
	const signed = weights.add(new Int8Array([-1, -7, 3, -3, -1, 1, -3, -5, 1, 3, -5, 1, 5, -1, -5]), 0.5, -3);
	const transposed = weights.add(
		new Uint8Array([129, 130, 127, 126, 128, 130, 131, 127, 132, 128, 130, 129, 129, 131, 127]),
		1,
		128,
	);
	const cpu = openSpeechCpu(weights.words, 75, 75);
	cpu.io.set([1, 2, -1, 0, -2, 3, 1, 1, 1, 2, 0, 0, 0, 1, 0]);
	cpu.run(dispatch => {
		dispatch("loadState", 1, 1, 1, 0, 0, 15);
		linear(dispatch, 0, 15, signed, 2, 3, 5);
		linear(dispatch, 0, 25, signed, 5, 3, 5);
		linear(dispatch, 0, 50, transposed, 5, 3, 5, true);
		dispatch("saveState", 1, 1, 1, 15, 0, 60);
	});
	const expected = [6, -4, -3, 3, 8, -7, 6, 14, -1, -9, 2, 0, 6, 3, 3, 2, -4, 6, 0, 2, 2, 0, -1, 2, 3];
	expect(Array.from(cpu.io.subarray(0, 60))).toEqual([...expected.slice(0, 10), ...expected, ...expected]);
	cpu.close();
});

it("retains Nemotron's last two subsampled rows, pads after ReLU and flattens channel before frequency", () => {
	const weights = new PackedWeights();
	const first = new Int8Array(256 * 9);
	first[8] = 1;
	first[17] = -1;
	const bias = new Float32Array(256);
	bias[2] = 9;
	const w0 = weights.add(first);
	const b0 = weights.add(bias);
	const depth = new Float32Array(256 * 9);
	depth[8] = depth[17] = depth[18] = 1;
	const w2 = weights.add(depth);
	depth[18] = 0;
	depth[26] = 1;
	const w5 = weights.add(depth);
	const zero = weights.add(bias.fill(0));
	bias[1] = 1;
	const b3 = weights.add(bias);
	bias[1] = 0;
	bias[0] = -1;
	const b6 = weights.add(bias);
	const front = 5 * 33 * 256;
	const stride = 17 * 256;
	const cpu = openSpeechCpu(weights.words, front + 2 * stride, 2 * stride);
	cpu.io[16 * 128] = 7;
	cpu.io[16 * 128 + 8] = -2;
	cpu.io[24 * 128] = 5;
	cpu.run(dispatch => {
		dispatch("subsampleFront", 32, 9, 2, 0, w0, b0, w2, zero, 25, 13, 65, 5, 33, 2, 2);
		dispatch("subsampleDepth", 2, 17, 2, 0, front, b3, w5, zero, 5, 33, 17, 2, 2);
		dispatch("subsampleFlatten", 8, 2, 1, front, 0, b6, 17);
		dispatch("saveState", 68, 1, 1, 0, 0, 2 * stride);
	});
	expect([cpu.io[0], cpu.io[1], cpu.io[17], cpu.io[18], cpu.io[34], cpu.io[35], cpu.io[stride]]).toEqual([
		6, 0, 1, 3, 0, 9, 4,
	]);
	cpu.close();
});

it("restores wrapped attention and causal convolution rings without losing relative positions or the current chunk", () => {
	const width = 1024;
	const weights = new PackedWeights();
	const bias = new Float32Array(width);
	bias[0] = 1;
	const u = weights.add(bias);
	bias[0] = 0;
	bias[1] = 1;
	const v = weights.add(bias);
	const taps = new Int8Array(9 * width);
	taps.set([1, 2, -1], 6);
	const kernel = weights.add(taps);
	const words = 2 * width;
	const state = 3 * words;
	const cursor = state + 148 * width;
	const query = cursor + 1;
	const pos = query + words;
	const out = pos + 5 * width;
	const cpu = openSpeechCpu(weights.words, out + words, out + words);
	const { io } = cpu;
	io[cursor] = 279;
	io[0] = Math.sqrt(128) * Math.LN2;
	io[words] = 2;
	io[words + width] = 4;
	io[2 * words] = 3;
	io[2 * words + width] = 5;
	cpu.run(dispatch => {
		dispatch("loadState", Math.ceil(query / 128), 1, 1, 0, 0, query);
		dispatch("encCommit", 1, 1, 1, 0, state, cursor, 2, words);
		dispatch("saveState", Math.ceil((query - state) / 128), 1, 1, state, state, query - state);
	});
	expect(io[cursor]).toBe(1);
	const snapshot = io.slice(state, query);
	io.fill(0);
	cpu.run(dispatch => dispatch("loadState", Math.ceil(query / 128), 1, 1, 0, 0, query));
	io.set(snapshot, state);
	io[words] = 8;
	io[words + width] = 16;
	io[2 * words] = 7;
	io[2 * words + width] = 11;
	io[pos + 3 * width + 1] = Math.sqrt(128) * Math.LN2;
	cpu.run(dispatch => {
		dispatch("loadState", Math.ceil(out / 128), 1, 1, 0, 0, out);
		dispatch("encAttention", 8, 2, 1, query, 0, words, pos, u, v, 2, 2, state, cursor);
		dispatch("encDepth", 8, 2, 1, 2 * words, out, kernel, 0, 2, state, cursor);
		dispatch("saveState", 16, 1, 1, query, 0, words);
		dispatch("saveState", 16, 1, 1, out, words, words);
	});
	// Content doubles the first cached key. Relative position doubles that
	// same key for query 0, but doubles the second cached key for query 1.
	expect(io[0]).toBeCloseTo(36 / 7, 5);
	expect(io[width]).toBeCloseTo(6, 5);
	expect([io[words], io[words + width]]).toEqual([6, 8]);
	cpu.close();
});

it("applies Parakeet's centered folded convolution and normalizes the updated residual in place", () => {
	const weights = new PackedWeights();
	const taps = new Float32Array(1024 * 9);
	taps.set([2, 1], 3);
	const filter = weights.add(taps);
	const bias = weights.add(new Float32Array(1024).fill(-1));
	const gamma = weights.add(new Float32Array(1024).fill(2));
	const cpu = openSpeechCpu(weights.words, 4096, 4096);
	cpu.io[0] = 7;
	cpu.io[1024] = 11;
	cpu.run(dispatch => {
		dispatch("loadState", 16, 1, 1, 0, 0, 2048);
		dispatch("encDepth", 8, 2, 1, 0, 2048, filter, bias, 2, 0, 0);
		dispatch("saveState", 16, 1, 1, 2048, 0, 2048);
		dispatch("encNorm", 2, 1, 1, 0, 0, gamma, bias, 1, 2048, 0);
		dispatch("saveState", 16, 1, 1, 0, 2048, 2048);
	});
	const first = 6 / (1 + Math.exp(-6));
	expect(cpu.io[0]).toBeCloseTo(first, 5);
	expect(cpu.io[1024]).toBeCloseTo(24, 5);
	const delta = 7 + 0.5 * (first + 1 / (1 + Math.E));
	const std = Math.sqrt((delta * delta * 1023) / (1024 * 1024) + 1e-5);
	expect(cpu.io[2048]).toBeCloseTo((2 * delta * 1023) / (1024 * std) - 1, 4);
	expect(cpu.io[2049]).toBeCloseTo((-2 * delta) / (1024 * std) - 1, 5);
	cpu.close();
});

it("starts prediction from blank without stale gates and carries the IOFC cell to the next emission", () => {
	const weights = new PackedWeights();
	const embed = weights.add(new Int8Array([8, 8, 8, 8, 0, 0, 0, 4]), 0.25);
	const log3 = Math.log(3);
	const bias = weights.add(new Float32Array([log3, 0, 0, 0, 0, -log3, log3, 0]));
	const cpu = openSpeechCpu(weights.words, 10, 10);
	cpu.io.fill(30);
	cpu.run(dispatch => {
		dispatch("loadState", 1, 1, 1, 0, 0, 10);
		dispatch("predictionEmbed", 1, 1, 1, embed, 1, 0, 4);
		dispatch("predictionLstm", 1, 1, 1, 0, bias, 8, 1, 1);
		dispatch("saveState", 1, 1, 1, 8, 0, 2);
	});
	const cell = 0.75 * Math.tanh(1);
	expect(cpu.io[0]).toBeCloseTo(0.25 * Math.tanh(cell), 6);
	expect(cpu.io[1]).toBeCloseTo(cell, 6);
	cpu.io.set([0, 0, -log3, -1]);
	cpu.run(dispatch => {
		dispatch("loadState", 1, 1, 1, 4, 0, 4);
		dispatch("predictionLstm", 1, 1, 1, 0, bias, 8, 1, 0);
		dispatch("saveState", 1, 1, 1, 8, 0, 2);
	});
	expect(cpu.io[0]).toBeCloseTo(0.25 * Math.tanh(cell / 2), 6);
	expect(cpu.io[1]).toBeCloseTo(cell / 2, 6);
	cpu.close();
});

it("breaks joiner ties by first token and keeps TDT duration logits outside the partial vocabulary block", () => {
	const weights = new PackedWeights();
	const bias = new Float32Array(135);
	bias[126] = 1;
	bias[129] = 2;
	bias[134] = 4;
	const base = weights.add(bias);
	const cpu = openSpeechCpu(weights.words, 135, 135);
	cpu.io.set([5, 6, 7, 6, 10, 20, 30, 40, 50], 126);
	cpu.run(dispatch => {
		dispatch("loadState", 2, 1, 1, 0, 0, 135);
		dispatch("joinerScores", 2, 1, 1, 0, base, 130, 5, 4);
	});
	expect(Array.from(cpu.io.subarray(0, 9))).toEqual([6, 126, 8, 129, 10, 20, 30, 40, 54]);
	cpu.close();
});
