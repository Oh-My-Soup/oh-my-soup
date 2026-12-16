import type { Checkpoint } from "../inference/checkpoint";
import type { LinearEngine } from "../inference/linear";
import { openSpeechGpu, type SpeechGpu } from "./vulkan/gpu";
import attentionSource from "./whisper-attention.slang" with { type: "text" };

export interface WhisperConfig {
	d_model: number;
	num_mel_bins: number;
	max_source_positions: number;
	max_target_positions: number;
	encoder_layers: number;
	decoder_layers: number;
	encoder_attention_heads: number;
	decoder_attention_heads: number;
	encoder_ffn_dim: number;
	decoder_ffn_dim: number;
	vocab_size: number;
}

export function openWhisperAttention(config: WhisperConfig): SpeechGpu {
	const words = config.max_source_positions * config.d_model;
	// The speech dispatcher requires a bound weights buffer. Attention itself
	// has no static parameters; the projections belong to LinearEngine.
	return openSpeechGpu(new Uint32Array(1), 2 * words, 3 * words, attentionSource, ["whisperKV", "whisperAttention"]);
}

// In-place scaled dot-product attention for both the encoder's CPU path and
// one-token causal/cross-attention. Unwritten KV slots are never consulted.
export function whisperAttention(
	query: Float32Array,
	key: Float32Array,
	value: Float32Array,
	width: number,
	heads: number,
	rows: number,
	scores: Float64Array,
): void {
	const size = width / heads;
	const scale = 1 / Math.sqrt(size);
	for (let head = 0; head < width; head += size) {
		for (let q = head; q < query.length; q += width) {
			let peak = -Infinity;
			for (let t = 0, k = head; t < rows; t++, k += width) {
				let dot = 0;
				for (let j = 0; j < size; j++) dot += query[q + j]! * key[k + j]!;
				scores[t] = dot * scale;
				peak = Math.max(peak, scores[t]!);
			}
			let sum = 0;
			for (let t = 0; t < rows; t++) {
				const probability = Math.exp(scores[t]! - peak);
				sum += probability;
				scores[t] = probability;
			}
			query.fill(0, q, q + size);
			for (let t = 0, v = head; t < rows; t++, v += width) {
				const p = scores[t]! / sum;
				for (let j = 0; j < size; j++) query[q + j] = query[q + j]! + p * value[v + j]!;
			}
		}
	}
}

function gelu(x: Float32Array): void {
	// A&S 26.2.17: approximate the normal tail directly, as in encoder.slang.
	for (let i = 0; i < x.length; i++) {
		const z = x[i]!;
		const t = 1 / (1 + 0.2316419 * Math.abs(z));
		const poly = t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
		const tail = 0.3989422804 * Math.exp(-0.5 * z * z) * poly;
		x[i] = z * (z < 0 ? tail : 1 - tail);
	}
}

export function layerNorm(weights: Checkpoint, prefix: string, width: number) {
	const gain = weights.get(`${prefix}.weight`, [width]);
	const bias = weights.get(`${prefix}.bias`, [width]);
	return (x: Float32Array, out: Float32Array) => {
		for (let offset = 0; offset < x.length; offset += width) {
			let sum = 0;
			let squares = 0;
			for (let i = offset; i < offset + width; i++) {
				const v = x[i]!;
				sum += v;
				squares += v * v;
			}
			const mean = sum / width;
			const scale = 1 / Math.sqrt(Math.max(0, squares / width - mean * mean) + 1e-5);
			for (let j = 0; j < width; j++) out[offset + j] = (x[offset + j]! - mean) * scale * gain[j]! + bias[j]!;
		}
	};
}

function dense(weights: Checkpoint, engine: LinearEngine, prefix: string, inputs: number, outputs: number) {
	return engine.linear(
		weights.get(`${prefix}.weight`, [outputs, inputs]),
		inputs,
		outputs,
		weights.get(`${prefix}.bias`, [outputs]),
	);
}

function add(x: Float32Array, delta: Float32Array): void {
	for (let i = 0; i < x.length; i++) x[i] = x[i]! + delta[i]!;
}

export function attentionLayer(weights: Checkpoint, engine: LinearEngine, prefix: string, width: number) {
	const output = dense(weights, engine, `${prefix}.out_proj`, width, width);
	return {
		normalize: layerNorm(weights, `${prefix}_layer_norm`, width),
		query: dense(weights, engine, `${prefix}.q_proj`, width, width),
		key: engine.linear(weights.get(`${prefix}.k_proj.weight`, [width, width]), width, width),
		value: dense(weights, engine, `${prefix}.v_proj`, width, width),
		project(x: Float32Array, context: Float32Array, scratch: Float32Array) {
			add(x, output(context, scratch));
		},
	};
}

export function feedForward(weights: Checkpoint, engine: LinearEngine, prefix: string, width: number, hidden: number) {
	const normalize = layerNorm(weights, `${prefix}.final_layer_norm`, width);
	const expand = dense(weights, engine, `${prefix}.fc1`, width, hidden);
	const contract = dense(weights, engine, `${prefix}.fc2`, hidden, width);
	return (x: Float32Array, scratch: Float32Array, wide: Float32Array) => {
		normalize(x, scratch);
		gelu(expand(scratch, wide));
		add(x, contract(wide, scratch));
	};
}

// Conv1d weights are [out, in, tap]. Pack only the three taps consumed at
// each output position, including one zero on each side, and project all rows.
function convolution(
	weights: Checkpoint,
	engine: LinearEngine,
	name: string,
	inputs: number,
	width: number,
	stride: number,
) {
	const project = engine.linear(
		weights.get(`${name}.weight`, [width, inputs, 3]),
		inputs * 3,
		width,
		weights.get(`${name}.bias`, [width]),
	);
	return (x: Float32Array, out: Float32Array, columns: Float32Array) => {
		let i = 0;
		for (let row = 0; row < x.length; row += inputs * stride) {
			for (let j = row; j < row + inputs; j++) {
				columns[i++] = x[j - inputs] ?? 0;
				columns[i++] = x[j]!;
				columns[i++] = x[j + inputs] ?? 0;
			}
		}
		gelu(project(columns, out));
	};
}

export function openWhisperEncoder(weights: Checkpoint, engine: LinearEngine, config: WhisperConfig) {
	const { d_model: width, num_mel_bins: bins, max_source_positions: rows, encoder_attention_heads: heads } = config;
	const conv1 = convolution(weights, engine, "model.encoder.conv1", bins, width, 1);
	const conv2 = convolution(weights, engine, "model.encoder.conv2", width, width, 2);
	const positions = weights.get("model.encoder.embed_positions.weight", [rows, width]);
	const layers = Array.from({ length: config.encoder_layers }, (_, i) => {
		const prefix = `model.encoder.layers.${i}`;
		return {
			self: attentionLayer(weights, engine, `${prefix}.self_attn`, width),
			ff: feedForward(weights, engine, prefix, width, config.encoder_ffn_dim),
		};
	});
	const normalize = layerNorm(weights, "model.encoder.layer_norm", width);
	// Reuse the first convolution's output for the downsampled residual and
	// its normalized copy; the FFN expansion also holds im2col and CPU Q/K/V.
	const n = rows * width;
	const first = new Float32Array(2 * n);
	const x = first.subarray(0, n);
	const scratch = first.subarray(n);
	const wide = new Float32Array(rows * config.encoder_ffn_dim);
	const columns1 = wide.subarray(0, rows * 6 * bins);
	const columns2 = wide.subarray(0, 3 * n);
	const scores = new Float64Array(rows);
	return (features: Float32Array, gpu?: SpeechGpu) => {
		conv1(features, first, columns1);
		conv2(first, x, columns2);
		add(x, positions);
		const qkv = gpu?.io ?? wide;
		const query = qkv.subarray(0, n);
		const key = qkv.subarray(n, 2 * n);
		const value = qkv.subarray(2 * n, 3 * n);
		for (const { self, ff } of layers) {
			self.normalize(x, scratch);
			self.query(scratch, query);
			self.key(scratch, key);
			self.value(scratch, value);
			if (gpu) {
				gpu.run(dispatch => {
					dispatch("whisperKV", Math.ceil(n / 128), 1, 1, rows, width);
					dispatch("whisperAttention", rows, heads, 1, rows, width);
				});
			} else {
				whisperAttention(query, key, value, width, heads, rows, scores);
			}
			self.project(x, query, scratch);
			ff(x, scratch, wide);
		}
		normalize(x, x);
		return x;
	};
}
