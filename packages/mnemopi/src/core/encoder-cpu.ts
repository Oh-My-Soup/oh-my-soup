import type { LocalEmbeddingModel } from "./embeddings";
import { loadSlangTokenizer } from "./slang-tokenizer";
import { loadSlangWeights, type SlangWeights } from "./slang-weights";

// Bun supports half precision typed arrays; the workspace targets ES2024.
declare const Float16Array: new (buffer: ArrayBufferLike, offset: number, length: number) => ArrayLike<number>;

interface Projection {
	inputs: number;
	weights: Float32Array;
	bias: Float32Array;
}

interface Norm {
	gamma: Float32Array;
	beta: Float32Array;
}

/** Consume the same FP16 tables and weight/bias pairs as the Slang dispatch plan. */
function unpack({ tensors, width, intermediate, layers }: SlangWeights) {
	// Release packed weights as we go, particularly for the 24-layer E5 encoder.
	tensors.reverse();
	function next(): ArrayLike<number> {
		const bytes = tensors.pop();
		if (!bytes) throw new Error("Incomplete encoder weights");
		// Inline ONNX raw_data can be unaligned.
		const aligned = bytes.byteOffset % 2 ? bytes.slice() : bytes;
		return new Float16Array(aligned.buffer, aligned.byteOffset, aligned.length / 2);
	}
	function norm(): Norm {
		return { gamma: new Float32Array(next()), beta: new Float32Array(next()) };
	}
	function projection(inputs: number, outputs: number): Projection {
		// Transpose once so each output's dot product streams contiguous FP32 values.
		const source = next();
		const weights = new Float32Array(inputs * outputs);
		for (let base = 0; base < outputs; base += 32) {
			const end = Math.min(base + 32, outputs);
			for (let i = 0; i < inputs; i++) {
				for (let j = base; j < end; j++) weights[j * inputs + i] = source[i * outputs + j];
			}
		}
		return { inputs, weights, bias: new Float32Array(next()) };
	}
	// Don't expand the vocabulary: only the rows selected by the tokenizer are read.
	const words = next();
	const positions = next();
	const types = next();
	const embeddings = norm();
	const blocks = Array.from({ length: layers }, () => ({
		qkv: projection(width, 3 * width),
		attention: projection(width, width),
		attentionNorm: norm(),
		up: projection(width, intermediate),
		down: projection(intermediate, width),
		outputNorm: norm(),
	}));
	return { words, positions, types, embeddings, blocks };
}

function dense(
	src: Float32Array,
	dst: Float32Array,
	rows: number,
	{ inputs, weights, bias }: Projection,
	firstRowOnly = 0,
): void {
	const columns = bias.length;
	for (let col = 0; col < columns; col++) {
		const start = col * inputs;
		const count = col < firstRowOnly ? 1 : rows;
		let row = 0;
		// Keep a weight row hot across the sequence. Share each load between four
		// independent accumulators, without padding short or odd-length inputs.
		for (; row + 4 <= count; row += 4) {
			let a = 0;
			let b = 0;
			let c = 0;
			let d = 0;
			const offset = row * inputs;
			for (let k = 0; k < inputs; k++) {
				const w = weights[start + k];
				const i = offset + k;
				a += w * src[i];
				b += w * src[i + inputs];
				c += w * src[i + 2 * inputs];
				d += w * src[i + 3 * inputs];
			}
			const j = row * columns + col;
			dst[j] = a + bias[col];
			dst[j + columns] = b + bias[col];
			dst[j + 2 * columns] = c + bias[col];
			dst[j + 3 * columns] = d + bias[col];
		}
		for (; row < count; row++) {
			let sum = 0;
			const offset = row * inputs;
			for (let k = 0; k < inputs; k++) sum += weights[start + k] * src[offset + k];
			dst[row * columns + col] = sum + bias[col];
		}
	}
}

function normalize(
	hidden: Float32Array,
	rows: number,
	{ gamma, beta }: Norm,
	epsilon: number,
	projection?: Float32Array,
): void {
	const width = gamma.length;
	for (let start = 0; start < rows * width; start += width) {
		let sum = 0;
		for (let i = start; i < start + width; i++) {
			if (projection) hidden[i] += projection[i];
			sum += hidden[i];
		}
		const mean = sum / width;
		let squares = 0;
		for (let i = start; i < start + width; i++) {
			const centered = hidden[i] - mean;
			squares += centered * centered;
		}
		const scale = 1 / Math.sqrt(squares / width + epsilon);
		for (let j = 0; j < width; j++) hidden[start + j] = (hidden[start + j] - mean) * scale * gamma[j] + beta[j];
	}
}

function attend(
	qkv: Float32Array,
	context: Float32Array,
	scores: Float32Array,
	width: number,
	heads: number,
	rows: number,
	queries: number,
): void {
	const size = width / heads;
	const scale = 1 / Math.sqrt(size);
	const pitch = 3 * width;
	context.fill(0, 0, queries * width);
	for (let row = 0; row < queries; row++) {
		for (let head = 0; head < width; head += size) {
			const query = row * pitch + head;
			let peak = -Infinity;
			for (let i = 0; i < rows; i++) {
				const key = i * pitch + width + head;
				let dot = 0;
				for (let j = 0; j < size; j++) dot += qkv[query + j] * qkv[key + j];
				scores[i] = dot * scale;
				peak = Math.max(peak, scores[i]);
			}
			const out = row * width + head;
			let sum = 0;
			for (let i = 0; i < rows; i++) {
				const weight = Math.exp(scores[i] - peak);
				sum += weight;
				const value = i * pitch + 2 * width + head;
				for (let j = 0; j < size; j++) context[out + j] += weight * qkv[value + j];
			}
			for (let j = 0; j < size; j++) context[out + j] /= sum;
		}
	}
}

function activate(values: Float32Array, count: number, activation: SlangWeights["activation"]): void {
	for (let i = 0; i < count; i++) {
		const x = values[i];
		if (activation === 1) {
			values[i] = 0.5 * x * (1 + Math.tanh(0.7978845608 * x * (1 + 0.044715 * x * x)));
		} else {
			// Same normal-tail approximation as encoder.slang (A&S 26.2.17).
			const t = 1 / (1 + 0.2316419 * Math.abs(x));
			const poly = t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
			const tail = 0.3989422804 * Math.exp(-0.5 * x * x) * poly;
			values[i] = x * (x < 0 ? tail : 1 - tail);
		}
	}
}

function pool(hidden: Float32Array, width: number, rows: number): number[] {
	const vector: number[] = [];
	vector.length = width;
	let squares = 0;
	for (let j = 0; j < width; j++) {
		let sum = hidden[j];
		for (let i = 1; i < rows; i++) sum += hidden[i * width + j];
		const x = sum / rows;
		vector[j] = x;
		squares += x * x;
	}
	if (!Number.isFinite(squares) || squares < 1e-24) throw new Error(`Invalid CPU embedding: squared norm ${squares}`);
	const scale = 1 / Math.sqrt(squares);
	for (let j = 0; j < width; j++) vector[j] = Math.fround(vector[j] * scale);
	return vector;
}

export async function openCpuEncoder(modelPath: string, pooling: "cls" | "mean"): Promise<LocalEmbeddingModel> {
	const weights = await loadSlangWeights(modelPath);
	const { width, heads, intermediate, vocab, maxRows, positionOffset, epsilon, activation } = weights;
	const tokenizer = await loadSlangTokenizer(modelPath, maxRows);
	const { words, positions, types, embeddings, blocks } = unpack(weights);
	// No await inside forward: concurrent requests can safely share the same scratch.
	const hidden = new Float32Array(maxRows * width);
	const context = new Float32Array(maxRows * width);
	const wide = new Float32Array(maxRows * Math.max(3 * width, intermediate));
	const scores = new Float32Array(maxRows);
	function forward(ids: readonly number[]): number[] {
		const rows = ids.length;
		if (!rows || rows > maxRows) throw new RangeError(`Invalid token count: ${rows}`);
		for (let i = 0; i < rows; i++) {
			const id = ids[i];
			if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new RangeError(`Invalid token ID: ${id}`);
			const word = id * width;
			const position = (i + positionOffset) * width;
			for (let j = 0; j < width; j++) hidden[i * width + j] = words[word + j] + positions[position + j] + types[j];
		}
		normalize(hidden, rows, embeddings, epsilon);
		for (let i = 0; i < blocks.length; i++) {
			const block = blocks[i];
			// The last CLS query still attends to every key/value, but no other
			// final query, attention output or MLP row can influence the result.
			const cls = pooling === "cls" && i === blocks.length - 1;
			const queries = cls ? 1 : rows;
			dense(hidden, wide, rows, block.qkv, cls ? width : 0);
			attend(wide, context, scores, width, heads, rows, queries);
			dense(context, wide, queries, block.attention);
			normalize(hidden, queries, block.attentionNorm, epsilon, wide);
			dense(hidden, wide, queries, block.up);
			activate(wide, queries * intermediate, activation);
			dense(wide, context, queries, block.down);
			normalize(hidden, queries, block.outputNorm, epsilon, context);
		}
		return pool(hidden, width, pooling === "cls" ? 1 : rows);
	}
	return {
		async *embed(texts, batchSize = 256) {
			if (!Number.isInteger(batchSize) || batchSize < 1) throw new RangeError(`Invalid batch size: ${batchSize}`);
			for (let start = 0; start < texts.length; start += batchSize) {
				const batch = batchSize >= texts.length ? texts : texts.slice(start, start + batchSize);
				const encodings = await tokenizer.encodeBatch(batch);
				yield encodings.map(encoding => forward(encoding.getIds()));
			}
		},
	};
}
