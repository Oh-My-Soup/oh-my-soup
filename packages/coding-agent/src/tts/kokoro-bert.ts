import type { Checkpoint } from "../inference/checkpoint";
import type { Linear, LinearEngine } from "../inference/linear";

const EMBEDDING = 128;
const HIDDEN = 768;
const HEAD = 64;
const INTERMEDIATE = 2048;
const LAYERS = 12;
const EPSILON = 1e-12;

export function kokoroLinear(
	weights: Checkpoint,
	engine: LinearEngine,
	prefix: string,
	inputs: number,
	outputs: number,
): Linear {
	return engine.linear(
		weights.get(`${prefix}.weight`, [outputs, inputs]),
		inputs,
		outputs,
		weights.get(`${prefix}.bias`, [outputs]),
	);
}

/** Normalize channels independently at each token, unlike the vocoder's temporal instance norm. */
export function layerNorm(
	x: Float32Array,
	gamma: Float32Array,
	beta: Float32Array,
	epsilon: number,
	residual?: Float32Array,
): void {
	const width = gamma.length;
	if (residual) {
		for (let i = 0; i < x.length; i++) x[i] += residual[i];
	}
	for (let offset = 0; offset < x.length; offset += width) {
		let sum = 0;
		for (let j = 0; j < width; j++) sum += x[offset + j];
		const mean = sum / width;
		let variance = 0;
		for (let j = 0; j < width; j++) {
			const centered = x[offset + j] - mean;
			variance += centered * centered;
		}
		const scale = 1 / Math.sqrt(variance / width + epsilon);
		for (let j = 0; j < width; j++) x[offset + j] = (x[offset + j] - mean) * scale * gamma[j] + beta[j];
	}
}

// Every position, including the two boundary tokens, attends to the full utterance.
// Once a query head has scored all keys, its storage becomes the context head.
function attend(query: Float32Array, key: Float32Array, value: Float32Array, scores: Float32Array): void {
	const scale = 1 / Math.sqrt(HEAD);
	for (let q = 0; q < query.length; q += HEAD) {
		const head = q % HIDDEN;
		let max = -Infinity;
		for (let t = 0, k = head; t < scores.length; t++, k += HIDDEN) {
			let dot = 0;
			for (let j = 0; j < HEAD; j++) dot += query[q + j] * key[k + j];
			scores[t] = dot * scale;
			max = Math.max(max, scores[t]);
		}
		query.fill(0, q, q + HEAD);
		let sum = 0;
		for (let t = 0, v = head; t < scores.length; t++, v += HIDDEN) {
			const weight = Math.exp(scores[t] - max);
			sum += weight;
			for (let j = 0; j < HEAD; j++) query[q + j] += weight * value[v + j];
		}
		const inverse = 1 / sum;
		for (let j = 0; j < HEAD; j++) query[q + j] *= inverse;
	}
}

function norm(weights: Checkpoint, prefix: string, width: number) {
	const gamma = weights.get(`${prefix}.weight`, [width]);
	const beta = weights.get(`${prefix}.bias`, [width]);
	return (x: Float32Array, residual?: Float32Array) => layerNorm(x, gamma, beta, EPSILON, residual);
}

export function openKokoroBert(weights: Checkpoint, engine: LinearEngine): (ids: readonly number[]) => Float32Array {
	const words = weights.get("bert.embeddings.word_embeddings.weight", [178, EMBEDDING]);
	const positions = weights.get("bert.embeddings.position_embeddings.weight", [512, EMBEDDING]);
	const types = weights.get("bert.embeddings.token_type_embeddings.weight", [2, EMBEDDING]);
	// PL-BERT has a single segment, so the token type is always zero.
	for (let i = 0; i < words.length; i++) words[i] += types[i % EMBEDDING];

	const embedNorm = norm(weights, "bert.embeddings.LayerNorm", EMBEDDING);
	const embed = kokoroLinear(weights, engine, "bert.encoder.embedding_hidden_mapping_in", EMBEDDING, HIDDEN);
	// All twelve passes share one layer. Kokoro consumes the sequence, not ALBERT's pooled output.
	const layer = "bert.encoder.albert_layer_groups.0.albert_layers.0";
	const query = kokoroLinear(weights, engine, `${layer}.attention.query`, HIDDEN, HIDDEN);
	const key = kokoroLinear(weights, engine, `${layer}.attention.key`, HIDDEN, HIDDEN);
	const value = kokoroLinear(weights, engine, `${layer}.attention.value`, HIDDEN, HIDDEN);
	const dense = kokoroLinear(weights, engine, `${layer}.attention.dense`, HIDDEN, HIDDEN);
	const attentionNorm = norm(weights, `${layer}.attention.LayerNorm`, HIDDEN);
	const ffn = kokoroLinear(weights, engine, `${layer}.ffn`, HIDDEN, INTERMEDIATE);
	const ffnOutput = kokoroLinear(weights, engine, `${layer}.ffn_output`, INTERMEDIATE, HIDDEN);
	const outputNorm = norm(weights, `${layer}.full_layer_layer_norm`, HIDDEN);
	const project = kokoroLinear(weights, engine, "bert_encoder", HIDDEN, 512);

	return ids => {
		const embeddings = new Float32Array(ids.length * EMBEDDING);
		for (let t = 0; t < ids.length; t++) {
			const word = ids[t] * EMBEDDING;
			const pos = t * EMBEDDING;
			for (let j = 0; j < EMBEDDING; j++) embeddings[pos + j] = words[word + j] + positions[pos + j];
		}
		embedNorm(embeddings);
		const hidden = embed(embeddings);
		const q = new Float32Array(hidden.length);
		const k = new Float32Array(hidden.length);
		const v = new Float32Array(hidden.length);
		const scores = new Float32Array(ids.length);
		const intermediate = new Float32Array(ids.length * INTERMEDIATE);
		const geluScale = Math.sqrt(2 / Math.PI);
		for (let pass = 0; pass < LAYERS; pass++) {
			query(hidden, q);
			key(hidden, k);
			value(hidden, v);
			attend(q, k, v, scores);
			const attention = dense(q, k);
			attentionNorm(attention, hidden);
			ffn(attention, intermediate);
			// ALBERT uses gelu_new (tanh approximation), not erf GELU.
			for (let i = 0; i < intermediate.length; i++) {
				const x = intermediate[i];
				intermediate[i] = 0.5 * x * (1 + Math.tanh(geluScale * (x + 0.044715 * x * x * x)));
			}
			ffnOutput(intermediate, hidden);
			outputNorm(hidden, attention);
		}
		return project(hidden);
	};
}
