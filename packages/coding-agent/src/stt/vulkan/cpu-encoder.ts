import type { CpuMemory } from "./cpu-common";

const MEL = 128;
const CHANNELS = 256;
const WIDTH = 1024;
const HEAD = 128;
const HISTORY = 70;
const CONV_HISTORY = 8;
const STATE_STRIDE = (2 * HISTORY + CONV_HISTORY) * WIDTH;

function swish(x: number): number {
	return x / (1 + Math.exp(-x));
}

/** CPU equivalents of subsample.slang and encoder.slang. Only the command stream's
 * scratch offsets hold persistent state, so save/load covers stream switches. */
export class CpuEncoder {
	// Three half-rate rows suffice for the next 3x3 depthwise convolution.
	readonly #front = new Float32Array(3 * 65 * CHANNELS);
	readonly #content = new Float32Array(HEAD);
	readonly #relative = new Float32Array(HEAD);
	readonly #scores = new Float32Array(384);

	constructor(readonly memory: CpuMemory) {}

	#frontRow(row: number, frames: number, bins: number, pad: number, kernel: Float32Array, bias: Float32Array): void {
		const { io } = this.memory;
		const out = this.#front;
		const start = (row % 3) * bins * CHANNELS;
		out.fill(0, start, start + bins * CHANNELS);
		for (let bin = 0; bin < bins; bin++) {
			const dst = start + bin * CHANNELS;
			for (let y = 0; y < 3; y++) {
				const t = row * 2 + y - pad;
				if (t < 0 || t >= frames) continue;
				for (let x = 0; x < 3; x++) {
					const f = bin * 2 + x - pad;
					if (f < 0 || f >= MEL) continue;
					const sample = io[t * MEL + f];
					const tap = y * 3 + x;
					for (let c = 0; c < CHANNELS; c++) out[dst + c] += sample * kernel[c * 9 + tap];
				}
			}
			for (let c = 0; c < CHANNELS; c++) out[dst + c] = Math.max(0, out[dst + c] + bias[c]);
		}
	}

	// Conv 2 consumes the three-row ring after ReLU. Conv 5 reads full scratch
	// rows, applying the pointwise bias and ReLU only inside the unpadded grid.
	#depthRow(
		input: Float32Array,
		src: number,
		dst: number,
		first: number,
		rows: number,
		bins: number,
		outBins: number,
		pad: number,
		kernel: Float32Array,
		bias: Float32Array,
		inputBias?: Float32Array,
	): void {
		const { s } = this.memory;
		s.fill(0, dst, dst + outBins * CHANNELS);
		for (let bin = 0; bin < outBins; bin++) {
			const out = dst + bin * CHANNELS;
			for (let y = 0; y < 3; y++) {
				const row = first + y;
				if (row < 0 || row >= rows) continue;
				const start = src + (inputBias ? row : row % 3) * bins * CHANNELS;
				for (let x = 0; x < 3; x++) {
					const f = bin * 2 + x - pad;
					if (f < 0 || f >= bins) continue;
					const at = start + f * CHANNELS;
					const tap = y * 3 + x;
					for (let c = 0; c < CHANNELS; c++) {
						const value = inputBias ? Math.max(0, input[at + c] + inputBias[c]) : input[at + c];
						s[out + c] += value * kernel[c * 9 + tap];
					}
				}
			}
			for (let c = 0; c < CHANNELS; c++) s[out + c] += bias[c];
		}
	}

	front([dst, w0, b0, w2, b2, frames, rows1, bins1, rows2, bins2, pad, drop]: number[]): void {
		const k0 = this.memory.vector(w0, CHANNELS * 9);
		const bias0 = this.memory.vector(b0, CHANNELS);
		const k2 = this.memory.vector(w2, CHANNELS * 9);
		const bias2 = this.memory.vector(b2, CHANNELS);
		let next = Math.max(0, 2 * drop - pad);
		for (let row = 0; row < rows2; row++) {
			const first = (row + drop) * 2 - pad;
			while (next < rows1 && next < first + 3) this.#frontRow(next++, frames, bins1, pad, k0, bias0);
			this.#depthRow(this.#front, 0, dst + row * bins2 * CHANNELS, first, rows1, bins1, bins2, pad, k2, bias2);
		}
	}

	subsampleDepth(rows: number, [src, dst, b3, w5, b5, rows2, bins2, bins3, pad, drop]: number[]): void {
		const bias3 = this.memory.vector(b3, CHANNELS);
		const k5 = this.memory.vector(w5, CHANNELS * 9);
		const bias5 = this.memory.vector(b5, CHANNELS);
		for (let row = 0; row < rows; row++) {
			const first = row * 2 + drop - pad;
			const out = dst + row * bins3 * CHANNELS;
			this.#depthRow(this.memory.s, src, out, first, rows2, bins2, bins3, pad, k5, bias5, bias3);
		}
	}

	flatten(rows: number, [src, dst, b6, bins]: number[]): void {
		const { s } = this.memory;
		const bias = this.memory.vector(b6, CHANNELS);
		for (let row = 0; row < rows; row++) {
			const base = row * bins * CHANNELS;
			for (let c = 0; c < CHANNELS; c++) {
				for (let f = 0; f < bins; f++) {
					s[dst + base + c * bins + f] = Math.max(0, s[src + base + f * CHANNELS + c] + bias[c]);
				}
			}
		}
	}

	bias(rows: number, [dst, base]: number[]): void {
		const { s } = this.memory;
		const bias = this.memory.vector(base, WIDTH);
		for (let row = 0; row < rows; row++) {
			for (let i = 0; i < WIDTH; i++) s[dst + row * WIDTH + i] += bias[i];
		}
	}

	positions(rows: number, [dst, start, zero]: number[]): void {
		const { s } = this.memory;
		for (let c = 0; c < WIDTH; c += 2) {
			const frequency = Math.fround(Math.exp(Math.fround(c * Math.fround(-Math.log(10000) / WIDTH))));
			for (let row = 0; row < rows; row++) {
				const phase = Math.fround((start + row - zero) * frequency);
				const at = dst + row * WIDTH + c;
				s[at] = Math.sin(phase);
				s[at + 1] = Math.cos(phase);
			}
		}
	}

	norm(rows: number, [src, dst, g, b, mode, update, residual]: number[]): void {
		const { s } = this.memory;
		const gamma = this.memory.vector(g, WIDTH);
		const beta = this.memory.vector(b, WIDTH);
		const step = mode === 1 ? 0.5 : mode === 2 ? 1 : 0;
		for (let row = 0; row < rows; row++) {
			const start = row * WIDTH;
			let sum = 0;
			for (let i = start; i < start + WIDTH; i++) {
				let x = s[src + i];
				if (step) {
					x = Math.fround(x + step * s[update + i]);
					s[residual + i] = x;
				}
				sum += x;
			}
			const mean = sum / WIDTH;
			const values = (step ? residual : src) + start;
			let squares = 0;
			for (let c = 0; c < WIDTH; c++) {
				const v = s[values + c] - mean;
				squares += v * v;
			}
			const invStd = 1 / Math.sqrt(squares / WIDTH + 1e-5);
			for (let c = 0; c < WIDTH; c++) {
				const value = (s[values + c] - mean) * invStd * gamma[c] + beta[c];
				s[dst + start + c] = mode === 3 ? swish(value) : value;
			}
		}
	}

	silu(count: number, start: number): void {
		const { s } = this.memory;
		for (let i = start; i < start + count; i++) s[i] = swish(s[i]);
	}

	attention(heads: number, [query, key, value, pos, u, v, cached, rows, state, cursor]: number[]): void {
		const { s } = this.memory;
		const biasU = this.memory.vector(u, WIDTH);
		const biasV = this.memory.vector(v, WIDTH);
		const count = cached + rows;
		const first = cached ? (s[cursor] + HISTORY - cached) % HISTORY : 0;
		const content = this.#content;
		const relative = this.#relative;
		const scores = this.#scores;
		for (let row = 0; row < rows; row++) {
			for (let head = 0; head < heads * HEAD; head += HEAD) {
				const q = query + row * WIDTH + head;
				for (let c = 0; c < HEAD; c++) {
					content[c] = s[q + c] + biasU[head + c];
					relative[c] = s[q + c] + biasV[head + c];
				}
				let high = -Infinity;
				for (let k = 0; k < count; k++) {
					const at = k < cached ? state + ((first + k) % HISTORY) * WIDTH : key + (k - cached) * WIDTH;
					const p = pos + (count - 1 + row - k) * WIDTH + head;
					let dot = 0;
					for (let c = 0; c < HEAD; c++) dot += content[c] * s[at + head + c] + relative[c] * s[p + c];
					scores[k] = dot / Math.sqrt(HEAD);
					high = Math.max(high, scores[k]);
				}
				let sum = 0;
				s.fill(0, q, q + HEAD);
				for (let k = 0; k < count; k++) {
					const probability = Math.exp(scores[k] - high);
					sum += probability;
					const at =
						k < cached ? state + (HISTORY + ((first + k) % HISTORY)) * WIDTH : value + (k - cached) * WIDTH;
					for (let c = 0; c < HEAD; c++) s[q + c] += probability * s[at + head + c];
				}
				for (let c = 0; c < HEAD; c++) s[q + c] /= sum;
			}
		}
	}

	glu(rows: number, [src, dst]: number[]): void {
		const { s } = this.memory;
		for (let row = 0; row < rows; row++) {
			const start = src + row * 2 * WIDTH;
			for (let c = 0; c < WIDTH; c++)
				s[dst + row * WIDTH + c] = s[start + c] / (1 + Math.exp(-s[start + WIDTH + c]));
		}
	}

	depth([src, dst, kernel, bias, rows, state, cursor]: number[]): void {
		const { s } = this.memory;
		const taps = this.memory.vector(kernel, WIDTH * 9);
		const folded = cursor ? undefined : this.memory.vector(bias, WIDTH);
		const history = state + 2 * HISTORY * WIDTH;
		for (let row = 0; row < rows; row++) {
			const out = dst + row * WIDTH;
			s.fill(0, out, out + WIDTH);
			for (let tap = 0; tap <= CONV_HISTORY; tap++) {
				const t = row + tap - (cursor ? CONV_HISTORY : 4);
				if (t >= rows || (!cursor && t < 0)) continue;
				const at = t < 0 ? history + ((s[cursor] + t + CONV_HISTORY) % CONV_HISTORY) * WIDTH : src + t * WIDTH;
				for (let c = 0; c < WIDTH; c++) s[out + c] += s[at + c] * taps[c * 9 + tap];
			}
			if (folded) {
				for (let c = 0; c < WIDTH; c++) s[out + c] = swish(s[out + c] + folded[c]);
			}
		}
	}

	commit(layers: number, [staging, state, cursors, rows, words]: number[]): void {
		const { s } = this.memory;
		// Both rings have finished reading the old slots. A cursor modulo
		// lcm(70, 8) preserves the phase of each even across stream switches.
		for (let layer = 0; layer < layers; layer++) {
			const cursor = s[cursors + layer];
			const base = state + layer * STATE_STRIDE;
			for (let row = 0; row < rows; row++) {
				const slot = cursor + row;
				const key = base + (slot % HISTORY) * WIDTH;
				const conv = base + (2 * HISTORY + (slot % CONV_HISTORY)) * WIDTH;
				const src = staging + layer * 3 * words + row * WIDTH;
				s.copyWithin(key, src, src + WIDTH);
				s.copyWithin(key + HISTORY * WIDTH, src + words, src + words + WIDTH);
				s.copyWithin(conv, src + 2 * words, src + 2 * words + WIDTH);
			}
			s[cursors + layer] = (cursor + rows) % 280;
		}
	}
}
