import { decodeOnnx, type OnnxGraph, type OnnxNode, type OnnxTensor } from "@oh-my-soup/pi-mnemopi/core/onnx-reader";

// TensorProto.DataType values, also used by common.slang.
const FLOAT = 1;
const UINT8 = 2;
const INT8 = 3;
const QUANTIZED = "_quantized";
const HEADER_WORDS = 3;
const MAX_WORDS = 0x3fff_ffff; // Vulkan storage buffer byte range is a uint32.

interface Weight {
	base: number;
	scale: number;
	zero: number;
	type: number;
	raw: Uint8Array;
}

interface Layout {
	words: number;
	weights: Map<OnnxTensor, Weight>;
}

/** Scalar quantization parameters can be [] or [1] (one LSTM direction). */
function scalar(graph: OnnxGraph, name: string, type: number): number {
	const tensor = graph.initializers.get(name);
	if (
		!tensor ||
		tensor.dataType !== type ||
		(tensor.dims.length && (tensor.dims.length !== 1 || tensor.dims[0] !== 1))
	) {
		throw new Error(`${name}: expected a scalar of ONNX type ${type}`);
	}
	if (tensor.scalar !== undefined) return tensor.scalar;
	const { raw } = tensor;
	if (raw?.length !== (type === FLOAT ? 4 : 1)) throw new Error(`${name}: invalid scalar data`);
	const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
	if (type === FLOAT) return view.getFloat32(0, true);
	return type === INT8 ? view.getInt8(0) : view.getUint8(0);
}

/** Lookup and packing plan for one ONNX graph. Only needed during construction. */
export class Tensors {
	readonly graph: OnnxGraph;
	readonly #layout: Layout;
	readonly #products: OnnxNode[];
	readonly #matrixNames = new Map<string, string>();

	constructor(graph: OnnxGraph, layout: Layout) {
		this.graph = graph;
		this.#layout = layout;
		this.#products = graph.nodes.filter(node => node.op === "MatMulInteger");
	}

	get(name: string, dims: readonly number[]): number {
		const { initializers } = this.graph;
		const tensor = initializers.get(name) ?? initializers.get(`${name}${QUANTIZED}`);
		if (!tensor) throw new Error(`Missing speech tensor: ${name}`);
		if (tensor.dims.length !== dims.length || tensor.dims.some((dim, i) => dim !== dims[i])) {
			throw new Error(`${name}: expected shape [${dims}], got [${tensor.dims}]`);
		}
		const layout = this.#layout;
		const known = layout.weights.get(tensor);
		if (known) return known.base;

		const { dataType: type, raw } = tensor;
		let scale = 1;
		let zero = 0;
		if (tensor.name.endsWith(QUANTIZED)) {
			if (type !== UINT8 && type !== INT8) throw new Error(`${name}: expected UINT8 or INT8 weights`);
			const stem = tensor.name.slice(0, -QUANTIZED.length);
			scale = scalar(this.graph, `${stem}_scale`, FLOAT);
			zero = scalar(this.graph, `${stem}_zero_point`, type);
			if (!(scale > 0 && Number.isFinite(scale))) throw new Error(`${name}: invalid quantization scale`);
			const min = type === INT8 ? -128 : 0;
			if (!Number.isInteger(zero) || zero < min || zero > min + 255) throw new Error(`${name}: invalid zero point`);
		} else if (type !== FLOAT) {
			throw new Error(`${name}: expected FLOAT weights`);
		}
		let bytes = type === FLOAT ? 4 : 1;
		for (const dim of dims) {
			if (!Number.isSafeInteger(dim) || dim < 1) throw new Error(`${name}: invalid dimension ${dim}`);
			bytes *= dim;
		}
		if (raw?.length !== bytes) throw new Error(`${name}: expected ${bytes} bytes of raw tensor data`);
		const base = layout.words;
		const end = base + HEADER_WORDS + Math.ceil(bytes / 4);
		if (end > MAX_WORDS) throw new Error("Speech weights exceed Vulkan storage buffer range");
		layout.weights.set(tensor, { base, scale, zero, type, raw });
		layout.words = end;
		return base;
	}

	matrix(outputFragment: string, inputs: number, outputs: number): number {
		let name = this.#matrixNames.get(outputFragment);
		if (!name) {
			let product: OnnxNode | undefined;
			for (const node of this.#products) {
				if (!node.output.includes(outputFragment)) continue;
				if (product) throw new Error(`Ambiguous MatMulInteger output: ${outputFragment}`);
				product = node;
			}
			name = product?.inputs[1];
			if (!name?.endsWith(QUANTIZED)) throw new Error(`Missing MatMulInteger weight for ${outputFragment}`);
			this.#matrixNames.set(outputFragment, name);
		}
		return this.get(name, [inputs, outputs]);
	}
}

/** One shared weight buffer and one scratch address space for all three graphs. */
export class SpeechWeights {
	readonly #graphs: OnnxGraph[] = [];
	#layout: Layout | undefined = { words: 0, weights: new Map() };
	#scratchWords = 0;

	get scratchWords(): number {
		return this.#scratchWords;
	}

	alloc(count: number): number {
		const base = this.#scratchWords;
		if (!Number.isSafeInteger(count) || count < 1 || base + count > MAX_WORDS) {
			throw new Error(`Invalid speech scratch allocation: ${count} words`);
		}
		this.#scratchWords += count;
		return base;
	}

	async load(file: string): Promise<Tensors> {
		const model = Bun.file(file);
		if (model.size > 0x7fff_ffff) throw new Error(`Speech ONNX protobuf exceeds 2 GiB: ${file}`);
		const bytes = await model.bytes();
		if (!this.#layout) throw new Error("Speech weights already packed");
		const graph = decodeOnnx(bytes);
		this.#graphs.push(graph);
		return new Tensors(graph, this.#layout);
	}

	finish(): Uint32Array {
		const layout = this.#layout;
		if (!layout) throw new Error("Speech weights already packed");
		// Copy borrowed, potentially unaligned ONNX payloads straight to their
		// final word boundaries. The last partial word is zero-padded.
		const words = new Uint32Array(layout.words);
		const floats = new Float32Array(words.buffer);
		const bytes = new Uint8Array(words.buffer);
		for (const { base, scale, zero, type, raw } of layout.weights.values()) {
			floats[base] = scale;
			words[base + 1] = zero;
			words[base + 2] = type;
			bytes.set(raw, (base + HEADER_WORDS) * 4);
		}
		// Even an unused initializer's subarray pins the whole encoder file.
		layout.weights.clear();
		this.#layout = undefined;
		for (const graph of this.#graphs) {
			graph.initializers.clear();
			graph.nodes.length = 0;
		}
		this.#graphs.length = 0;
		return words;
	}
}
