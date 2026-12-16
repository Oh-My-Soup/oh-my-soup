import { openSpeechGpu, type SpeechGpu } from "../stt/vulkan/gpu";
import source from "./linear.slang" with { type: "text" };

export type Linear = (x: Float32Array, out?: Float32Array) => Float32Array;

// Bun supports binary16 arrays; the workspace targets ES2024.
interface Halves extends ArrayLike<number> {
	set(values: Float32Array, offset?: number): void;
	subarray(start: number, end: number): Halves;
}
declare const Float16Array: new (buffer: ArrayBuffer) => Halves;

type Device = "auto" | "cpu" | "vulkan";
type Bits = 1 | 2 | 4 | 8 | 16 | 32;

function precision(dtype: string): Bits {
	switch (dtype) {
		case "fp32":
			return 32;
		case "auto":
		case "fp16":
			return 16;
		case "q8":
		case "int8":
		case "uint8":
			return 8;
		case "bnb4":
		case "q4":
		case "q4f16":
			return 4;
		case "q2":
		case "q2f16":
			return 2;
		case "q1":
		case "q1f16":
			return 1;
		default:
			throw new Error(`Unsupported linear dtype: ${dtype}`);
	}
}

// NormalFloat4 codebook. Put it at the start of each bnb4 binding so the two
// backends use exactly the same values, including the asymmetric zero bin.
const NF4 = new Float32Array([
	-1, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0, 0.0795803, 0.1609302, 0.2461123,
	0.33791524, 0.44070983, 0.562617, 0.72295684, 1,
]);

function nearestNF4(value: number): number {
	let lo = 0;
	let hi = 15;
	while (lo < hi) {
		const mid = (lo + hi) >> 1;
		if (2 * value > NF4[mid] + NF4[mid + 1]) lo = mid + 1;
		else hi = mid;
	}
	return lo;
}

interface Packed {
	words: Uint32Array;
	floats: Float32Array;
	halves?: Halves;
	bias?: Float32Array;
}

interface Tile {
	set: number;
	base: number;
	bias: number;
	first: number;
	count: number;
}

interface Matrix {
	inputs: number;
	outputs: number;
	stride: number;
	data?: Packed;
	tiles: Tile[];
}

function asWords(x: Float32Array): Uint32Array {
	return new Uint32Array(x.buffer, x.byteOffset, x.length);
}

// Each row starts on a word boundary. A quantized group has up to 32 values:
// [offset:f32, scale:f32, codes:u32...], least significant code first. The
// last group uses only the words needed; no padding to the next full group.
function pack(
	weight: Float32Array,
	inputs: number,
	outputs: number,
	bias: Float32Array | undefined,
	bits: Bits,
	nf4: boolean,
): Matrix {
	const stride = Math.ceil((inputs * bits) / 32) + (bits < 16 ? 2 * Math.ceil(inputs / 32) : 0);
	const matrix: Matrix = { inputs, outputs, stride, tiles: [] };
	if (bits === 32) {
		matrix.data = { words: asWords(weight), floats: weight, bias };
		return matrix;
	}
	const words = new Uint32Array(outputs * stride);
	const floats = new Float32Array(words.buffer);
	matrix.data = { words, floats, bias };
	if (bits === 16) {
		const halves = new Float16Array(words.buffer);
		matrix.data.halves = halves;
		if (inputs % 2 === 0) halves.set(weight);
		else {
			for (let i = 0; i < outputs; i++) {
				halves.set(weight.subarray(i * inputs, (i + 1) * inputs), i * stride * 2);
			}
		}
		return matrix;
	}
	const mask = (1 << bits) - 1;
	let cursor = 0;
	for (let row = 0; row < outputs; row++) {
		const end = (row + 1) * inputs;
		for (let start = row * inputs; start < end; start += 32) {
			const stop = Math.min(start + 32, end);
			let low = weight[start];
			let high = low;
			for (let k = start + 1; k < stop; k++) {
				low = Math.min(low, weight[k]);
				high = Math.max(high, weight[k]);
			}
			const offset = nf4 ? 0 : low;
			const scale = nf4 ? Math.max(-low, high) : (high - low) / mask;
			floats[cursor++] = offset;
			floats[cursor++] = scale;
			const inverse = scale === 0 ? 0 : 1 / scale;
			let k = start;
			while (k < stop) {
				let word = 0;
				for (let shift = 0; shift < 32 && k < stop; shift += bits) {
					const value = (weight[k++] - offset) * inverse;
					word |= (nf4 ? nearestNF4(value) : Math.round(value)) << shift;
				}
				words[cursor++] = word;
			}
		}
	}
	return matrix;
}

// Decode each code once. For autoregressive steps, accumulate directly from
// the packed stream. For batches retain just one decoded row for reuse.
function quantizedDot(
	data: Packed,
	base: number,
	inputs: number,
	bits: Bits,
	nf4: boolean,
	x: ArrayLike<number>,
	decoded: Float32Array | undefined,
): number {
	const { words, floats } = data;
	const mask = (1 << bits) - 1;
	let sum = 0;
	let k = 0;
	while (k < inputs) {
		const offset = floats[base++];
		const scale = floats[base++];
		const end = Math.min(inputs, k + 32);
		while (k < end) {
			const word = words[base++];
			for (let shift = 0; shift < 32 && k < end; shift += bits) {
				const code = (word >>> shift) & mask;
				const w = Math.fround(offset + scale * (nf4 ? NF4[code] : code));
				if (decoded) decoded[k] = w;
				sum = Math.fround(sum + w * x[k++]);
			}
		}
	}
	return sum;
}

function projectCpu(
	matrix: Matrix,
	bits: Bits,
	nf4: boolean,
	x: ArrayLike<number>,
	out: Float32Array,
	rows: number,
	decoded: Float32Array | undefined,
): void {
	const { inputs, outputs, stride } = matrix;
	const data = matrix.data!;
	for (let col = 0; col < outputs; col++) {
		const bias = data.bias?.[col] ?? 0;
		let weights = data.halves ?? data.floats;
		let base = col * stride * (bits === 16 ? 2 : 1);
		let row = 0;
		if (bits < 16) {
			out[col] = quantizedDot(data, base, inputs, bits, nf4, x, decoded) + bias;
			if (rows === 1) continue;
			weights = decoded!;
			base = 0;
			row = 1;
		}
		for (; row < rows; row++) {
			const start = row * inputs;
			let sum = 0;
			for (let k = 0; k < inputs; k++) sum = Math.fround(sum + x[start + k] * weights[base + k]);
			out[row * outputs + col] = sum + bias;
		}
	}
}

// Vulkan 1.2 guarantees 128 MiB per storage binding. One shared four-MiB
// mapping stages inputs and receives outputs, independent of model size.
const BINDING_WORDS = 128 * 1024 * 256;
const IO_WORDS = 1024 * 1024;
const MAX_COLUMNS = 4 * 65_535; // four output columns per vector workgroup

function upload(matrices: Matrix[], nf4: boolean): SpeechGpu {
	const sets: Uint32Array[][] = [];
	let used = BINDING_WORDS;
	let ioWords = 1;
	for (const matrix of matrices) {
		const { inputs, outputs, stride, tiles } = matrix;
		const { words, bias } = matrix.data!;
		const width = stride + Number(!!bias);
		const capacity = Math.min(MAX_COLUMNS, Math.floor((BINDING_WORDS - (nf4 ? NF4.length : 0)) / width));
		if (!capacity || inputs > IO_WORDS) throw new RangeError(`Linear input width ${inputs} exceeds Vulkan tile size`);
		for (let first = 0; first < outputs; first += capacity) {
			const count = Math.min(capacity, outputs - first);
			if (used + count * width > BINDING_WORDS) {
				sets.push(nf4 ? [asWords(NF4)] : []);
				used = nf4 ? NF4.length : 0;
			}
			const set = sets.length - 1;
			const base = used;
			sets[set].push(words.subarray(first * stride, (first + count) * stride));
			used += count * stride;
			tiles.push({ set, base, bias: bias ? used : 0, first, count });
			if (bias) {
				sets[set].push(asWords(bias.subarray(first, first + count)));
				used += count;
			}
			ioWords = Math.max(ioWords, Math.max(inputs, count) * 128);
		}
	}
	ioWords = Math.min(ioWords, IO_WORDS);
	return openSpeechGpu(sets, ioWords, ioWords, source, ["stageInput", "projectVector", "projectBlock"]);
}

function projectGpu(
	gpu: SpeechGpu,
	matrix: Matrix,
	bits: Bits,
	nf4: boolean,
	x: Float32Array | Halves,
	out: Float32Array,
	rows: number,
): void {
	const { inputs, outputs, stride, tiles } = matrix;
	const { io } = gpu;
	const batch = Math.floor(io.length / Math.max(inputs, tiles[0].count));
	for (let start = 0; start < rows; start += batch) {
		const n = Math.min(rows - start, batch);
		io.set(n === rows ? x : x.subarray(start * inputs, (start + n) * inputs));
		for (const { set, base, bias, first, count } of tiles) {
			gpu.run(dispatch => {
				// All descriptor sets share device scratch. Upload X once per row
				// batch even when a vocabulary spans multiple weight bindings.
				if (!first) dispatch("stageInput", Math.ceil((n * inputs) / 128), 1, 1, n * inputs);
				const vector = n <= 4;
				dispatch(
					vector ? "projectVector" : "projectBlock",
					Math.ceil(count / (vector ? 4 : 32)),
					Math.ceil(n / 32),
					1,
					base,
					bias,
					stride,
					inputs,
					count,
					n,
					bits,
					Number(nf4),
				);
			}, set);
			if (count === outputs) out.set(io.subarray(0, n * count), start * outputs);
			else {
				for (let i = 0; i < n; i++) out.set(io.subarray(i * count, (i + 1) * count), (start + i) * outputs + first);
			}
		}
	}
}

/** Register [outputs, inputs] matrices, then prepare once before inference. */
export class LinearEngine {
	readonly #requested: Device;
	readonly #bits: Bits;
	readonly #nf4: boolean;
	readonly #roundInput: boolean;
	readonly #matrices: Matrix[] = [];
	#gpu?: SpeechGpu;
	#state: "loading" | "ready" | "closed" = "loading";
	#decoded?: Float32Array;
	#halves?: Halves;

	constructor(device: Device = "auto", dtype = "fp32") {
		this.#requested = device;
		this.#bits = precision(dtype);
		this.#nf4 = dtype === "bnb4";
		this.#roundInput = dtype.endsWith("f16");
	}

	get device(): string {
		return this.#gpu?.name ?? "cpu";
	}

	linear(weight: Float32Array, inputs: number, outputs: number, bias?: Float32Array): Linear {
		if (this.#state !== "loading") throw new Error("Cannot register a linear projection after prepare or close");
		if (
			!Number.isInteger(inputs) ||
			!Number.isInteger(outputs) ||
			inputs < 1 ||
			outputs < 1 ||
			weight.length !== inputs * outputs
		) {
			throw new RangeError(`Expected linear weight shape [${outputs}, ${inputs}], got ${weight.length} values`);
		}
		if (bias && bias.length !== outputs) throw new RangeError(`Expected linear bias of length ${outputs}`);
		const matrix = pack(weight, inputs, outputs, bias, this.#bits, this.#nf4);
		this.#matrices.push(matrix);
		return (x, out) => this.#project(matrix, x, out);
	}

	prepare(): void {
		if (this.#state !== "loading") throw new Error("Linear engine already prepared or closed");
		if (this.#requested !== "cpu") {
			try {
				this.#gpu = upload(this.#matrices, this.#nf4);
			} catch (error) {
				for (const matrix of this.#matrices) matrix.tiles.length = 0;
				if (this.#requested === "vulkan") throw error;
			}
			if (this.#gpu) {
				for (const matrix of this.#matrices) matrix.data = undefined;
				this.#matrices.length = 0;
			}
		}
		this.#state = "ready";
	}

	#project(matrix: Matrix, x: Float32Array, out?: Float32Array): Float32Array {
		if (this.#state !== "ready") throw new Error("Linear engine not prepared or closed");
		const { inputs, outputs } = matrix;
		const rows = x.length / inputs;
		if (!Number.isInteger(rows)) throw new RangeError(`Expected linear input rows of width ${inputs}`);
		const length = rows * outputs;
		if (out && out.length !== length) throw new RangeError(`Expected linear output of length ${length}`);
		out ??= new Float32Array(length);
		if (!rows) return out;
		let input: Float32Array | Halves = x;
		if (this.#roundInput) {
			if (!this.#halves || this.#halves.length < x.length)
				this.#halves = new Float16Array(new ArrayBuffer(x.length * 2));
			this.#halves.set(x);
			input = this.#halves.length === x.length ? this.#halves : this.#halves.subarray(0, x.length);
		} else if (
			x.buffer === out.buffer &&
			x.byteOffset < out.byteOffset + out.byteLength &&
			out.byteOffset < x.byteOffset + x.byteLength
		) {
			input = x.slice();
		}
		if (this.#gpu) projectGpu(this.#gpu, matrix, this.#bits, this.#nf4, input, out, rows);
		else {
			if (this.#bits < 16 && rows > 1 && (!this.#decoded || this.#decoded.length < inputs)) {
				this.#decoded = new Float32Array(inputs);
			}
			projectCpu(matrix, this.#bits, this.#nf4, input, out, rows, rows > 1 ? this.#decoded : undefined);
		}
		return out;
	}

	close(): void {
		this.#state = "closed";
		for (const matrix of this.#matrices) matrix.data = undefined;
		this.#matrices.length = 0;
		this.#decoded = undefined;
		this.#halves = undefined;
		this.#gpu?.close();
		this.#gpu = undefined;
	}
}
