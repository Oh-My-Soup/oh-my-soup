import { CpuMemory } from "./cpu-common";
import { CpuEncoder } from "./cpu-encoder";
import type { Dispatch, SpeechGpu } from "./gpu";

const LANES = 128;

function predictionLstm(memory: CpuMemory, [src, base, state, hidden, initial]: number[]): void {
	const { s } = memory;
	const gates = hidden * 4;
	const bias = memory.vector(base, 2 * gates);
	// ONNX IOFC. The initial blank must not consume stale recurrent gates or
	// cells, even when reusing the same workspace for a different stream.
	function gate(i: number): number {
		const recurrent = initial ? 0 : s[src + gates + i];
		return s[src + i] + recurrent + (bias[i] + bias[gates + i]);
	}
	for (let i = 0; i < hidden; i++) {
		let cell = Math.tanh(gate(i + 3 * hidden)) / (1 + Math.exp(-gate(i)));
		if (!initial) cell += s[state + hidden + i] / (1 + Math.exp(-gate(i + 2 * hidden)));
		s[state + hidden + i] = cell;
		s[state + i] = Math.tanh(cell) / (1 + Math.exp(-gate(i + hidden)));
	}
}

function joinerRelu(memory: CpuMemory, [enc, pred, encBase, predBase, dst, count]: number[]): void {
	const { s } = memory;
	const encBias = memory.vector(encBase, count);
	const predBias = memory.vector(predBase, count);
	for (let i = 0; i < count; i++) {
		const a = s[enc + i] + encBias[i];
		const b = s[pred + i] + predBias[i];
		s[dst + i] = Math.max(0, a + b);
	}
}

function joinerScores(memory: CpuMemory, groups: number, [src, base, vocab, durations, dst]: number[]): void {
	const { s, io } = memory;
	const bias = memory.vector(base, vocab + durations);
	for (let i = 0; i < durations; i++) io[dst + i] = s[src + vocab + i] + bias[vocab + i];
	// Return the first maximum in each block, excluding the TDT duration tail.
	for (let group = 0; group < groups; group++) {
		const start = group * LANES;
		const end = Math.min(vocab, start + LANES);
		let best = start;
		let high = -Infinity;
		for (let i = start; i < end; i++) {
			const score = Math.fround(s[src + i] + bias[i]);
			if (score > high) {
				high = score;
				best = i;
			}
		}
		io[2 * group] = high;
		io[2 * group + 1] = best;
	}
}

/** Execute the same full-tensor dispatches as SpeechGpu synchronously on the CPU.
 * Scratch, including projected positions and stream rings, survives submissions. */
export function openSpeechCpu(weights: Uint32Array, scratchWords: number, ioWords: number): SpeechGpu {
	let encoder: CpuEncoder | undefined = new CpuEncoder(new CpuMemory(weights, scratchWords, ioWords));
	const { io } = encoder.memory;
	let recording = false;
	const dispatch: Dispatch = (kernel, x, y, z, ...p) => {
		if (!recording || !encoder) throw new Error("Speech dispatch outside a recording");
		if (x >>> 0 !== x || y >>> 0 !== y || z >>> 0 !== z || x > 65535 || y > 65535 || z > 65535) {
			throw new Error(`Invalid workgroup count for ${kernel}: ${x} × ${y} × ${z}`);
		}
		if (!x || !y || !z) return;
		const memory = encoder.memory;
		const { s } = memory;
		switch (kernel) {
			case "loadState":
				return s.set(io.subarray(p[1], p[1] + p[2]), p[0]);
			case "saveState":
				return io.set(s.subarray(p[0], p[0] + p[2]), p[1]);
			case "linearPair":
			case "linearBlock":
				return memory.linear(p);
			case "subsampleFront":
				return encoder.front(p);
			case "subsampleDepth":
				return encoder.subsampleDepth(z, p);
			case "subsampleFlatten":
				return encoder.flatten(y, p);
			case "subsampleBias":
				return encoder.bias(y, p);
			case "encPositions":
				return encoder.positions(y, p);
			case "encNorm":
				return encoder.norm(x, p);
			case "encSilu":
				return encoder.silu(x * LANES, p[0]);
			case "encAttention":
				return encoder.attention(x, p);
			case "encGlu":
				return encoder.glu(y, p);
			case "encDepth":
				return encoder.depth(p);
			case "encCommit":
				return encoder.commit(x, p);
			case "predictionEmbed":
				return memory.read(p[0], p[1] * p[3], s, p[2], p[3]);
			case "predictionLstm":
				return predictionLstm(memory, p);
			case "joinerRelu":
				return joinerRelu(memory, p);
			case "joinerScores":
				return joinerScores(memory, x, p);
			default:
				throw new Error(`Unknown speech kernel: ${kernel}`);
		}
	};
	return {
		io,
		name: "cpu",
		run(record) {
			if (!encoder) throw new Error("Speech CPU closed");
			if (recording) throw new Error("Speech CPU already recording");
			recording = true;
			try {
				record(dispatch);
			} finally {
				recording = false;
			}
		},
		close() {
			if (recording) throw new Error("Cannot close the speech CPU while recording");
			encoder = undefined;
		},
	};
}
