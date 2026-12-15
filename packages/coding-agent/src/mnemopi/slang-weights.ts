import * as fs from "node:fs/promises";
import * as path from "node:path";
import { decodeOnnx, type OnnxGraph, type OnnxNode, type OnnxTensor } from "./onnx-reader";

// Bun provides Float16Array, but the workspace targets ES2024.
declare const Float16Array: new (length: number) => {
	readonly buffer: ArrayBuffer;
	[index: number]: number;
	set(source: Float32Array, offset: number): void;
};

export interface SlangWeights {
	width: number;
	intermediate: number;
	heads: number;
	layers: number;
	vocab: number;
	maxRows: number;
	positionOffset: number;
	epsilon: number;
	activation: 1 | 2;
	tensors: Uint8Array[];
}

// TensorProto.DataType
const FLOAT = 1;
const FLOAT16 = 10;

interface Weight {
	tensor: OnnxTensor;
	elements: number;
}

function dimension(config: Record<string, unknown>, key: string, limit: number): number {
	const value = config[key];
	if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > limit) {
		throw new Error(`Invalid or unsupported encoder dimension: ${key}`);
	}
	return value;
}

function indexNodes(nodes: OnnxNode[], layers: number) {
	const counts = new Map<string, number>();
	const products = new Map<string, OnnxNode>();
	const attention = new Map<string, OnnxNode>();
	for (const node of nodes) {
		counts.set(node.op, (counts.get(node.op) ?? 0) + 1);
		if (node.op === "MatMul") products.set(node.output, node);
		if (node.op === "Attention") attention.set(node.output, node);
	}
	const count = (op: string) => counts.get(op) ?? 0;
	if (count("Attention") + count("Softmax") !== layers) {
		throw new Error("Expected one self-attention block per encoder layer");
	}
	// ORT can replace GELU without updating the checkpoint's config.json.
	let activation: 1 | 2;
	if (count("FastGelu") === layers) activation = 1;
	else if (count("Erf") + count("BiasGelu") + count("Gelu") === layers) activation = 2;
	else throw new Error("Expected GELU or FastGelu in every encoder layer");

	// Transposed MatMul weights have arbitrary names. Trace the named bias back
	// to the product on either residual input of a fused SkipLayerNormalization.
	const projections = new Map<string, OnnxNode>();
	for (const { op, inputs } of nodes) {
		if (op !== "Add" && op !== "SkipLayerNormalization" && op !== "FastGelu" && op !== "BiasGelu") continue;
		const product = products.get(inputs[0]) ?? products.get(inputs[1]);
		if (!product) continue;
		for (const name of inputs) {
			if (name.endsWith(".bias") && !name.endsWith(".LayerNorm.bias")) projections.set(name, product);
		}
	}
	function projection(bias: string): OnnxNode {
		const node = projections.get(bias);
		if (!node) throw new Error(`Missing MatMul for ${bias}`);
		return node;
	}
	return { activation, attention, projection };
}

function layout(graph: OnnxGraph, config: Record<string, unknown>) {
	const width = dimension(config, "hidden_size", 1024);
	const intermediate = dimension(config, "intermediate_size", 4096);
	const heads = dimension(config, "num_attention_heads", width);
	const layers = dimension(config, "num_hidden_layers", 24);
	const vocab = dimension(config, "vocab_size", 262144);
	const types = dimension(config, "type_vocab_size", 65536);
	const positions = dimension(config, "max_position_embeddings", 65536);
	if (width % heads !== 0 || width / heads > 128) throw new Error("Invalid encoder attention head size");
	if ((config.position_embedding_type ?? "absolute") !== "absolute" || config.is_decoder) {
		throw new Error("Expected a bidirectional encoder with absolute positions");
	}
	let positionOffset = 0;
	if (config.model_type === "roberta" || config.model_type === "xlm-roberta") {
		const pad = config.pad_token_id;
		if (typeof pad !== "number" || !Number.isInteger(pad) || pad < 0 || pad + 1 >= positions) {
			throw new Error("Invalid position embedding offset");
		}
		positionOffset = pad + 1;
	}
	const maxRows = Math.min(512, positions - positionOffset);
	const epsilon = config.layer_norm_eps ?? 1e-12;
	if (typeof epsilon !== "number" || !Number.isFinite(Math.fround(epsilon)) || Math.fround(epsilon) <= 0) {
		throw new Error("Invalid encoder layer norm epsilon");
	}
	const { activation, attention, projection } = indexNodes(graph.nodes, layers);
	const plan: Weight[][] = [];
	let externalEnd = 0;

	// Validate the entire layout before allocating any FP16 storage. The two
	// lookup tables may need fewer rows than their complete ONNX payloads.
	function weight(name: string, rows: number, cols?: number, keepRows = rows): Weight {
		const tensor = graph.initializers.get(name);
		if (!tensor) throw new Error(`Missing encoder tensor: ${name}`);
		const { dims, dataType, external, raw } = tensor;
		if (dims.length !== (cols === undefined ? 1 : 2) || dims[0] !== rows || dims[1] !== cols) {
			throw new Error(`${name}: expected shape [${cols === undefined ? rows : `${rows},${cols}`}], got [${dims}]`);
		}
		if (dataType !== FLOAT && dataType !== FLOAT16) throw new Error(`${name}: expected FP32 or FP16 weights`);
		const bytes = rows * (cols ?? 1) * (dataType === FLOAT ? 4 : 2);
		if (external) {
			if ((external.length ?? bytes) !== bytes || !Number.isSafeInteger(external.offset + bytes)) {
				throw new Error(`${name}: invalid external tensor range`);
			}
			externalEnd = Math.max(externalEnd, external.offset + bytes);
		} else if (raw?.length !== bytes) {
			throw new Error(`${name}: expected ${bytes} bytes of raw tensor data`);
		}
		return { tensor, elements: keepRows * (cols ?? 1) };
	}
	function norm(name: string): void {
		plan.push([weight(`${name}.LayerNorm.weight`, width)], [weight(`${name}.LayerNorm.bias`, width)]);
	}
	function dense(bias: string, rows: number, cols: number): void {
		plan.push([weight(projection(bias).inputs[1], rows, cols)], [weight(bias, cols)]);
	}

	// Native upload order: five embedding tables, then twelve tensors per block.
	plan.push([weight("embeddings.word_embeddings.weight", vocab, width)]);
	plan.push([weight("embeddings.position_embeddings.weight", positions, width, maxRows + positionOffset)]);
	plan.push([weight("embeddings.token_type_embeddings.weight", types, width, 1)]);
	norm("embeddings");
	for (let i = 0; i < layers; i++) {
		const layer = `encoder.layer.${i}`;
		const outputBias = `${layer}.attention.output.dense.bias`;
		const fused = attention.get(projection(outputBias).inputs[0]);
		if (fused) {
			if (fused.heads !== heads) throw new Error(`${layer}: mismatched attention head count`);
			plan.push([weight(fused.inputs[1], width, 3 * width)], [weight(fused.inputs[2], 3 * width)]);
		} else {
			const matrices: Weight[] = [];
			const biases: Weight[] = [];
			for (const part of ["query", "key", "value"]) {
				const bias = `${layer}.attention.self.${part}.bias`;
				matrices.push(weight(projection(bias).inputs[1], width, width));
				biases.push(weight(bias, width));
			}
			plan.push(matrices, biases);
		}
		dense(outputBias, width, width);
		norm(`${layer}.attention.output`);
		dense(`${layer}.intermediate.dense.bias`, width, intermediate);
		dense(`${layer}.output.dense.bias`, intermediate, width);
		norm(`${layer}.output`);
	}
	const metadata = { width, intermediate, heads, layers, vocab, maxRows, positionOffset, epsilon, activation };
	return { metadata, plan, externalEnd };
}

async function readExternal(file: fs.FileHandle | undefined, tensor: OnnxTensor, target: Uint8Array, start: number) {
	if (!file || !tensor.external) throw new Error(`Missing external data for ${tensor.name}`);
	const position = tensor.external.offset + start;
	for (let done = 0; done < target.length;) {
		const { bytesRead } = await file.read(target, done, target.length - done, position + done);
		if (!bytesRead) throw new Error(`Truncated external tensor: ${tensor.name}`);
		done += bytesRead;
	}
}

async function pack(plan: Weight[][], width: number, file?: fs.FileHandle): Promise<Uint8Array[]> {
	const tensors: Uint8Array[] = [];
	// XLM-R's sidecar exceeds 2 GiB. Reuse at most 4 MiB of whole input rows,
	// converting straight into the final FP16 tables even for the vocabulary.
	const chunkElements = Math.floor(1048576 / width) * width;
	let scratch: Uint8Array | undefined;
	for (const parts of plan) {
		const { tensor: first, elements } = parts[0];
		if (parts.length === 1 && first.dataType === FLOAT16) {
			const bytes = first.raw?.subarray(0, elements * 2) ?? new Uint8Array(elements * 2);
			if (!first.raw) await readExternal(file, first, bytes, 0);
			tensors.push(bytes);
			continue;
		}
		const values = new Float16Array(elements * parts.length);
		const bytes = new Uint8Array(values.buffer);
		for (const [part, { tensor }] of parts.entries()) {
			const size = tensor.dataType === FLOAT ? 4 : 2;
			for (let start = 0; start < elements;) {
				let source = tensor.raw;
				let count = elements;
				if (!source) {
					scratch ??= new Uint8Array(chunkElements * 4);
					count = Math.min(chunkElements, elements - start);
					source = scratch.subarray(0, count * size);
					await readExternal(file, tensor, source, start * size);
				}
				if (parts.length === 1 && source.byteOffset % 4 === 0) {
					values.set(new Float32Array(source.buffer, source.byteOffset, count), start);
				} else {
					// ONNX raw_data can start at any byte. Unfused Q/K/V occupy
					// adjacent columns of each output row, not consecutive matrices.
					const view = new DataView(source.buffer, source.byteOffset, count * size);
					const columns = parts.length === 1 ? count : width;
					for (let row = 0; row < count; row += columns) {
						const dest = (start + row) * parts.length + part * width;
						if (size === 2) bytes.set(source.subarray(row * 2, (row + columns) * 2), dest * 2);
						else for (let j = 0; j < columns; j++) values[dest + j] = view.getFloat32((row + j) * 4, true);
					}
				}
				start += count;
			}
		}
		tensors.push(bytes);
	}
	return tensors;
}

export async function loadSlangWeights(modelPath: string): Promise<SlangWeights> {
	const directory = path.dirname(modelPath);
	const model = Bun.file(modelPath);
	if (model.size > 0x7fffffff) throw new Error("ONNX protobuf exceeds 2 GiB; expected external weights");
	const config: Record<string, unknown> = await Bun.file(path.join(directory, "config.json")).json();
	const { metadata, plan, externalEnd } = layout(decodeOnnx(await model.bytes()), config);
	if (!externalEnd) return { ...metadata, tensors: await pack(plan, metadata.width) };

	const sidecar = path.join(directory, "model.onnx_data");
	const info = await fs.lstat(sidecar);
	if (!info.isFile() || info.size < externalEnd) throw new Error("Invalid or truncated ONNX sidecar");
	const file = await fs.open(sidecar, "r");
	try {
		const opened = await file.stat();
		if (opened.dev !== info.dev || opened.ino !== info.ino) throw new Error("ONNX sidecar changed while opening");
		return { ...metadata, tensors: await pack(plan, metadata.width, file) };
	} finally {
		await file.close();
	}
}
