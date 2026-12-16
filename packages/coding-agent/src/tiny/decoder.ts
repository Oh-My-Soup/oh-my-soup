import type { Checkpoint } from "../inference/checkpoint";
import type { LinearEngine } from "../inference/linear";
import {
	normWeight,
	openDecoderAttention,
	openDecoderVocabulary,
	rmsNorm,
	stackProjections,
} from "./decoder-attention";
import { openFalcon } from "./falcon";

function openShortConv(weights: Checkpoint, engine: LinearEngine, layer: string, hidden: number, bcX: Float32Array) {
	const prefix = `${layer}.conv`;
	const kernelName = `${prefix}.conv.weight`;
	const taps = weights.shape(kernelName)[2];
	const kernel = weights.get(kernelName, [hidden, 1, taps]);
	const bias = (name: string, size: number) => {
		const key = `${prefix}.${name}.bias`;
		return weights.has(key) ? weights.get(key, [size]) : undefined;
	};
	const project = engine.linear(
		weights.get(`${prefix}.in_proj.weight`, [3 * hidden, hidden]),
		hidden,
		3 * hidden,
		bias("in_proj", 3 * hidden),
	);
	const output = engine.linear(
		weights.get(`${prefix}.out_proj.weight`, [hidden, hidden]),
		hidden,
		hidden,
		bias("out_proj", hidden),
	);
	const offset = bias("conv", hidden);
	const history = new Float32Array(taps * hidden);
	return (x: Float32Array, out: Float32Array, position: number) => {
		project(x, bcX);
		// Depthwise causal cross-correlation of B*x, then a second input-dependent gate C.
		const slot = (position % taps) * hidden;
		for (let i = 0; i < hidden; i++) history[slot + i] = bcX[i] * bcX[2 * hidden + i];
		if (offset) x.set(offset);
		else x.fill(0);
		const count = Math.min(position + 1, taps);
		for (let lag = 0; lag < count; lag++) {
			const row = ((position - lag) % taps) * hidden;
			const tap = taps - 1 - lag;
			for (let i = 0; i < hidden; i++) x[i] += history[row + i] * kernel[i * taps + tap];
		}
		for (let i = 0; i < hidden; i++) x[i] *= bcX[hidden + i];
		output(x, out);
	};
}

function addResidual(x: Float32Array, delta: Float32Array, norm: Float32Array | undefined, epsilon: number) {
	if (norm) rmsNorm(delta, delta, norm, epsilon);
	for (let i = 0; i < x.length; i++) x[i] += delta[i];
}

export interface TinyDecoder {
	reset(): void;
	/** Consume a prompt token without computing logits. */
	prefill(token: number): void;
	/** Logits storage is reused by the next step. */
	step(token: number): Float32Array;
}

/** One causal sequence at a time. The caller prepares the engine after registering the decoder. */
export function openDecoder(weights: Checkpoint, config: Record<string, unknown>, engine: LinearEngine): TinyDecoder {
	const type = config.model_type;
	if (type === "falcon_h1") return openFalcon(weights, config, engine);
	const lfm = type === "lfm2";
	const gemma = type === "gemma3_text";
	if (!lfm && !gemma && type !== "qwen2" && type !== "qwen3" && type !== "llama") {
		throw new Error(`Unsupported decoder model type: ${type}`);
	}
	const hidden = Number(config.hidden_size);
	const vocab = Number(config.vocab_size);
	const epsilon = Number(config.norm_eps ?? config.rms_norm_eps ?? 1e-6);
	const softcap = Number(config.final_logit_softcapping ?? 0);
	const embeddingScale = gemma ? Math.sqrt(hidden) : 1;
	const openAttention = openDecoderAttention(config, epsilon);
	const gateName = lfm ? "feed_forward.w1" : "mlp.gate_proj";
	const upName = lfm ? "feed_forward.w3" : "mlp.up_proj";
	const downName = lfm ? "feed_forward.w2" : "mlp.down_proj";
	// LFM's config may omit the intermediate size or report it before FFN alignment.
	const width = weights.shape(`model.layers.0.${gateName}.weight`)[0];
	const gateUp = new Float32Array(2 * width);
	const gated = gateUp.subarray(0, width);
	const bcX = new Float32Array(lfm ? 3 * hidden : 0);
	const layers = Array.from({ length: Number(config.num_hidden_layers) }, (_, index) => {
		const layer = `model.layers.${index}`;
		const norm = (name: string) => normWeight(weights, `${layer}.${name}`, hidden, gemma);
		const inputNorm = norm(lfm ? "operator_norm" : "input_layernorm");
		const afterMixer = gemma ? norm("post_attention_layernorm") : undefined;
		const beforeMlp = norm(lfm ? "ffn_norm" : gemma ? "pre_feedforward_layernorm" : "post_attention_layernorm");
		const afterMlp = gemma ? norm("post_feedforward_layernorm") : undefined;
		// LFM checkpoints span both full_attn_idxs and layer_types config schemas.
		const mix =
			lfm && weights.has(`${layer}.conv.conv.weight`)
				? openShortConv(weights, engine, layer, hidden, bcX)
				: openAttention(weights, engine, layer, index);
		const expand = stackProjections(
			weights,
			engine,
			hidden,
			[
				[`${layer}.${gateName}`, width],
				[`${layer}.${upName}`, width],
			],
			config.mlp_bias === true,
		);
		const down = `${layer}.${downName}`;
		const contract = engine.linear(
			weights.get(`${down}.weight`, [hidden, width]),
			width,
			hidden,
			config.mlp_bias === true ? weights.get(`${down}.bias`, [hidden]) : undefined,
		);
		return { inputNorm, afterMixer, beforeMlp, afterMlp, mix, expand, contract };
	});
	const finalNorm = normWeight(weights, lfm ? "model.embedding_norm" : "model.norm", hidden, gemma);
	const { embed, head } = openDecoderVocabulary(weights, engine, hidden, vocab);
	const x = new Float32Array(hidden);
	const normalized = new Float32Array(hidden);
	const delta = new Float32Array(hidden);
	const logits = new Float32Array(vocab);
	let position = 0;
	function advance(token: number) {
		embed(token, x);
		if (gemma) {
			for (let i = 0; i < hidden; i++) x[i] *= embeddingScale;
		}
		for (const layer of layers) {
			rmsNorm(x, normalized, layer.inputNorm, epsilon);
			layer.mix(normalized, delta, position);
			addResidual(x, delta, layer.afterMixer, epsilon);
			rmsNorm(x, normalized, layer.beforeMlp, epsilon);
			layer.expand(normalized, gateUp);
			for (let i = 0; i < width; i++) {
				const a = gateUp[i];
				const activation = gemma
					? 0.5 * a * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (a + 0.044715 * a * a * a)))
					: a / (1 + Math.exp(-a));
				gated[i] = activation * gateUp[i + width];
			}
			layer.contract(gated, delta);
			addResidual(x, delta, layer.afterMlp, epsilon);
		}
		position++;
	}

	return {
		reset() {
			// Both the KV and short-conv caches read only positions written in this sequence.
			position = 0;
		},
		prefill: advance,
		step(token: number): Float32Array {
			advance(token);
			rmsNorm(x, normalized, finalNorm, epsilon);
			head(normalized, logits);
			if (softcap) {
				for (let i = 0; i < vocab; i++) logits[i] = softcap * Math.tanh(logits[i] / softcap);
			}
			return logits;
		},
	};
}
