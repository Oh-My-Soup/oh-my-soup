import type { Checkpoint } from "../inference/checkpoint";
import type { LinearEngine } from "../inference/linear";

// The published tables are BF16 and can be larger than a gigabyte expanded.
// Keep their exact high words for lookup; the engine may overwrite its matrix.
function embeddingTable(matrix: Float32Array, tied: boolean) {
	const words = new Uint32Array(matrix.buffer, matrix.byteOffset, matrix.length);
	const packed = new Uint16Array(words.length);
	for (let i = 0; i < words.length; i++) {
		if (words[i] & 0xffff) return tied ? matrix.slice() : matrix;
		packed[i] = words[i] >>> 16;
	}
	return packed;
}

export function openDecoderVocabulary(weights: Checkpoint, engine: LinearEngine, hidden: number, vocab: number) {
	const tied = !weights.has("lm_head.weight");
	const matrix = weights.get("model.embed_tokens.weight", [vocab, hidden]);
	const table = embeddingTable(matrix, tied);
	const head = engine.linear(tied ? matrix : weights.get("lm_head.weight", [vocab, hidden]), hidden, vocab);
	return {
		head,
		embed(token: number, out: Float32Array) {
			if (!Number.isInteger(token) || token < 0 || token >= vocab) throw new Error(`Invalid token ID: ${token}`);
			const start = token * hidden;
			if (table instanceof Uint16Array) {
				const row = new Uint32Array(out.buffer, out.byteOffset, hidden);
				for (let i = 0; i < hidden; i++) row[i] = table[start + i] << 16;
			} else {
				for (let i = 0; i < hidden; i++) out[i] = table[start + i];
			}
		},
	};
}

export function normWeight(weights: Checkpoint, name: string, size: number, gemma: boolean) {
	const gain = weights.get(`${name}.weight`, [size]);
	if (gemma) {
		for (let i = 0; i < size; i++) gain[i] += 1;
	}
	return gain;
}

export function rmsNorm(x: Float32Array, out: Float32Array, gain: Float32Array, epsilon: number, offset = 0) {
	let sum = 0;
	for (let i = offset; i < offset + gain.length; i++) sum += x[i] * x[i];
	const scale = 1 / Math.sqrt(sum / gain.length + epsilon);
	for (let i = 0; i < gain.length; i++) out[offset + i] = x[offset + i] * scale * gain[i];
}

/** Fuse projections sharing the same input into a single engine dispatch. */
export function stackProjections(
	weights: Checkpoint,
	engine: LinearEngine,
	inputs: number,
	parts: readonly [string, number][],
	biased: boolean,
) {
	const rows = parts.reduce((total, [, count]) => total + count, 0);
	const matrix = new Float32Array(rows * inputs);
	const bias = biased ? new Float32Array(rows) : undefined;
	let offset = 0;
	for (const [name, count] of parts) {
		matrix.set(weights.get(`${name}.weight`, [count, inputs]), offset * inputs);
		bias?.set(weights.get(`${name}.bias`, [count]), offset);
		offset += count;
	}
	return engine.linear(matrix, inputs, rows, bias);
}

interface RopeParameters {
	rope_theta?: number;
	rope_type?: string;
	type?: string;
	factor: number;
	original_max_position_embeddings: number;
	low_freq_factor: number;
	high_freq_factor: number;
}

function rotary(size: number, theta: number, params?: RopeParameters) {
	const half = size / 2;
	const frequencies = new Float64Array(half);
	const cos = new Float32Array(half);
	const sin = new Float32Array(half);
	for (let i = 0; i < half; i++) {
		let frequency = theta ** (-i / half);
		if (params && (params.rope_type ?? params.type) === "llama3") {
			// Llama 3 scales long wavelengths and interpolates in the transition band.
			const cycles = (params.original_max_position_embeddings * frequency) / (2 * Math.PI);
			const mix = (cycles - params.low_freq_factor) / (params.high_freq_factor - params.low_freq_factor);
			frequency *= 1 / params.factor + (1 - 1 / params.factor) * Math.min(1, Math.max(0, mix));
		}
		frequencies[i] = frequency;
	}
	let last = -1;
	return (
		x: Float32Array,
		position: number,
		start: number,
		end: number,
		norm: Float32Array | undefined,
		eps: number,
	) => {
		// All layers of a given attention type share this token's angles.
		if (position !== last) {
			for (let i = 0; i < half; i++) {
				const angle = position * frequencies[i];
				cos[i] = Math.cos(angle);
				sin[i] = Math.sin(angle);
			}
			last = position;
		}
		for (let head = start; head < end; head += size) {
			if (norm) rmsNorm(x, x, norm, eps, head);
			for (let i = 0; i < half; i++) {
				const a = x[head + i];
				const b = x[head + half + i];
				x[head + i] = cos[i] * a - sin[i] * b;
				x[head + half + i] = cos[i] * b + sin[i] * a;
			}
		}
	};
}

// Append full-attention KV in pages rather than reserving the model's entire context
// or copying previous tokens on growth. Sliding layers reuse the pages as a ring.
const PAGE = 128;

export function openDecoderAttention(config: Record<string, unknown>, epsilon: number) {
	const hidden = Number(config.hidden_size);
	const heads = Number(config.num_attention_heads);
	const kvHeads = Number(config.num_key_value_heads ?? heads);
	const group = heads / kvHeads;
	const size = Number(config.head_dim ?? hidden / heads);
	if (!Number.isInteger(group) || group < 1 || size % 2 !== 0 || size < 2) {
		throw new Error(`Invalid decoder attention dimensions: ${heads} query heads, ${kvHeads} KV heads, width ${size}`);
	}
	const qWidth = heads * size;
	const kvWidth = kvHeads * size;
	const stride = 2 * kvWidth;
	const scale = Number(config.key_multiplier ?? 1) / Math.sqrt(Number(config.query_pre_attn_scalar ?? size));
	const softcap = Number(config.attn_logit_softcapping ?? 0);
	const params = (config.rope_parameters ?? config.rope_scaling) as RopeParameters | undefined;
	const globalRope = rotary(size, Number(params?.rope_theta ?? config.rope_theta ?? 10000), params);
	const gemma = config.model_type === "gemma3_text";
	const lfm = config.model_type === "lfm2";
	const localRope = gemma ? rotary(size, Number(config.rope_local_base_freq ?? 10000)) : globalRope;
	const types = config.layer_types as string[] | undefined;
	const qkv = new Float32Array(qWidth + stride);
	const query = qkv.subarray(0, qWidth);
	const kv = qkv.subarray(qWidth);
	let scores = new Float32Array(PAGE);

	return (weights: Checkpoint, engine: LinearEngine, layer: string, index: number) => {
		const prefix = `${layer}.self_attn`;
		const project = stackProjections(
			weights,
			engine,
			hidden,
			[
				[`${prefix}.q_proj`, qWidth],
				[`${prefix}.k_proj`, kvWidth],
				[`${prefix}.v_proj`, kvWidth],
			],
			config.model_type === "qwen2" || config.attention_bias === true,
		);
		const outputName = `${prefix}.${lfm ? "out_proj" : "o_proj"}`;
		const output = engine.linear(
			weights.get(`${outputName}.weight`, [hidden, qWidth]),
			qWidth,
			hidden,
			weights.has(`${outputName}.bias`) ? weights.get(`${outputName}.bias`, [hidden]) : undefined,
		);
		const normalize = lfm || gemma || config.model_type === "qwen3";
		const qNorm = normalize
			? normWeight(weights, `${prefix}.${lfm ? "q_layernorm" : "q_norm"}`, size, gemma)
			: undefined;
		const kNorm = normalize
			? normWeight(weights, `${prefix}.${lfm ? "k_layernorm" : "k_norm"}`, size, gemma)
			: undefined;
		const sliding = types
			? types[index] === "sliding_attention"
			: gemma
				? (index + 1) % Number(config.sliding_window_pattern ?? 6) !== 0
				: config.use_sliding_window === true && index >= Number(config.max_window_layers ?? 0);
		const window = sliding ? Number(config.sliding_window) : Infinity;
		const rotate = sliding ? localRope : globalRope;
		const pages: Float32Array[] = [];

		return (x: Float32Array, out: Float32Array, position: number) => {
			project(x, qkv);
			rotate(qkv, position, 0, qWidth, qNorm, epsilon);
			rotate(qkv, position, qWidth, qWidth + kvWidth, kNorm, epsilon);
			// Keys already encode absolute positions, so ring order is immaterial to softmax.
			const slot = position % window;
			const page = Math.floor(slot / PAGE);
			if (!pages[page]) pages[page] = new Float32Array(PAGE * stride);
			pages[page].set(kv, (slot % PAGE) * stride);
			const count = Math.min(position + 1, window);
			if (count > scores.length) scores = new Float32Array(scores.length * 2);

			for (let head = 0; head < heads; head++) {
				const q = head * size;
				const key = Math.floor(head / group) * size;
				let max = -Infinity;
				for (let start = 0; start < count; start += PAGE) {
					const cache = pages[start / PAGE];
					const end = Math.min(count, start + PAGE);
					for (let t = start, k = key; t < end; t++, k += stride) {
						let dot = 0;
						for (let d = 0; d < size; d++) dot += query[q + d] * cache[k + d];
						const score = dot * scale;
						scores[t] = softcap ? softcap * Math.tanh(score / softcap) : score;
						max = Math.max(max, scores[t]);
					}
				}
				// This head's query is dead; accumulate the weighted values in its place.
				query.fill(0, q, q + size);
				let denominator = 0;
				for (let start = 0; start < count; start += PAGE) {
					const cache = pages[start / PAGE];
					const end = Math.min(count, start + PAGE);
					for (let t = start, v = key + kvWidth; t < end; t++, v += stride) {
						const weight = Math.exp(scores[t] - max);
						denominator += weight;
						for (let d = 0; d < size; d++) query[q + d] += weight * cache[v + d];
					}
				}
				for (let d = 0; d < size; d++) query[q + d] /= denominator;
			}
			output(query, out);
		};
	};
}
