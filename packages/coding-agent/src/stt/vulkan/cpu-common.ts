// SpeechWeights stores a scale, signed zero point and TensorProto type before
// each word-aligned payload. Byte views also handle unaligned joiner rows.
const FLOAT = 1;
const INT8 = 3;
const HEADER = 3;
const PANEL = 32;

type Elements = Float32Array | Int8Array | Uint8Array;

/** Packed matrices stay packed. Only small, repeatedly used vectors and filters are expanded. */
export class CpuMemory {
	readonly s: Float32Array;
	readonly io: Float32Array;
	readonly #words: Uint32Array;
	readonly #float: Float32Array;
	readonly #signed: Int8Array;
	readonly #unsigned: Uint8Array;
	readonly #vectors = new Map<number, Float32Array>();
	#panel = new Float32Array(0);

	constructor(weights: Uint32Array, scratchWords: number, ioWords: number) {
		this.s = new Float32Array(scratchWords);
		this.io = new Float32Array(ioWords);
		this.#words = weights;
		this.#float = new Float32Array(weights.buffer, weights.byteOffset, weights.length);
		this.#signed = new Int8Array(weights.buffer, weights.byteOffset, weights.byteLength);
		this.#unsigned = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
	}

	#elements(base: number): Elements {
		const kind = this.#words[base + 2];
		return kind === FLOAT ? this.#float : kind === INT8 ? this.#signed : this.#unsigned;
	}

	read(base: number, start: number, out: Float32Array, dst: number, count: number): void {
		const data = this.#elements(base);
		const offset = ((base + HEADER) * 4) / data.BYTES_PER_ELEMENT + start;
		const scale = data === this.#float ? 1 : this.#float[base];
		const zero = data === this.#float ? 0 : this.#words[base + 1] | 0;
		for (let i = 0; i < count; i++) out[dst + i] = (data[offset + i] - zero) * scale;
	}

	vector(base: number, count: number): Float32Array {
		const known = this.#vectors.get(base);
		if (known && known.length >= count) return known;
		let values: Float32Array;
		if (this.#words[base + 2] === FLOAT) {
			values = this.#float.subarray(base + HEADER, base + HEADER + count);
		} else {
			values = new Float32Array(count);
			this.read(base, 0, values, 0, count);
		}
		this.#vectors.set(base, values);
		return values;
	}

	linear([src, dst, base, rows, inputs, outputs, transpose]: number[]): void {
		const data = this.#elements(base);
		const offset = ((base + HEADER) * 4) / data.BYTES_PER_ELEMENT;
		const scale = data === this.#float ? 1 : this.#float[base];
		const zero = data === this.#float ? 0 : this.#words[base + 1] | 0;
		const { s } = this;
		if (rows <= 2 && !transpose) {
			// Decoder and live encoder: one sequential pass over [input, output].
			// Apply the common quantization scale once per output, not per MAC.
			s.fill(0, dst, dst + rows * outputs);
			for (let k = 0; k < inputs; k++) {
				const w = offset + k * outputs;
				const a = s[src + k];
				if (rows === 2) {
					const b = s[src + inputs + k];
					for (let j = 0; j < outputs; j++) {
						const v = data[w + j] - zero;
						s[dst + j] += a * v;
						s[dst + outputs + j] += b * v;
					}
				} else if (a !== 0) {
					for (let j = 0; j < outputs; j++) s[dst + j] += a * (data[w + j] - zero);
				}
			}
			if (scale !== 1) {
				for (let i = dst, end = dst + rows * outputs; i < end; i++) s[i] *= scale;
			}
			return;
		}

		// The transposed convolution weights are already contiguous along K.
		// For batch MatMul, pack only one cache-sized panel at a time in that
		// layout and reuse it across all frames. Pad to break power-of-two strides.
		const pitch = transpose ? inputs : inputs + 1;
		if (!transpose && this.#panel.length < PANEL * pitch) this.#panel = new Float32Array(PANEL * pitch);
		const weights = transpose ? data : this.#panel;
		for (let first = 0; first < outputs; first += PANEL) {
			const count = Math.min(PANEL, outputs - first);
			if (!transpose) {
				for (let k = 0; k < inputs; k++) {
					const w = offset + k * outputs + first;
					for (let j = 0; j < count; j++) weights[j * pitch + k] = data[w + j];
				}
			}
			for (let j = 0; j < count; j++) {
				const w = transpose ? offset + (first + j) * inputs : j * pitch;
				let row = 0;
				let x = src;
				let y = dst + first + j;
				for (; row + 4 <= rows; row += 4, x += 4 * inputs, y += 4 * outputs) {
					let a = 0;
					let b = 0;
					let c = 0;
					let d = 0;
					for (let k = 0; k < inputs; k++) {
						const v = weights[w + k] - zero;
						a += s[x + k] * v;
						b += s[x + inputs + k] * v;
						c += s[x + 2 * inputs + k] * v;
						d += s[x + 3 * inputs + k] * v;
					}
					s[y] = a * scale;
					s[y + outputs] = b * scale;
					s[y + 2 * outputs] = c * scale;
					s[y + 3 * outputs] = d * scale;
				}
				for (; row < rows; row++, x += inputs, y += outputs) {
					let sum = 0;
					for (let k = 0; k < inputs; k++) sum += s[x + k] * (weights[w + k] - zero);
					s[y] = sum * scale;
				}
			}
		}
	}
}
