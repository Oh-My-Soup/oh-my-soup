import { describe, expect, it } from "bun:test";
import type { Checkpoint } from "@oh-my-soup/pi-coding-agent/inference/checkpoint";
import { LinearEngine } from "@oh-my-soup/pi-coding-agent/inference/linear";
import { openDecoder } from "@oh-my-soup/pi-coding-agent/tiny/decoder";

/** Small, exactly representable tensor tables, including nonuniform norm gains and independent Q/K/V. */
function fixture(type: string) {
	const lfm = type === "lfm2";
	const gemma = type === "gemma3_text";
	const hidden = gemma ? 6 : 8;
	const layers = lfm || gemma ? 2 : 1;
	const config = {
		model_type: type,
		hidden_size: hidden,
		vocab_size: 4,
		num_hidden_layers: layers,
		num_attention_heads: 2,
		num_key_value_heads: 1,
		head_dim: 4,
		...(lfm
			? { norm_eps: 1e-5, full_attn_idxs: [1], rope_parameters: { rope_theta: 16 } }
			: { rms_norm_eps: 1e-5, rope_theta: 16 }),
		...(gemma && { sliding_window: 2, sliding_window_pattern: 2, query_pre_attn_scalar: 9, rope_local_base_freq: 4 }),
		...(type === "llama" && {
			rope_scaling: {
				rope_type: "llama3",
				factor: 8,
				original_max_position_embeddings: 8,
				low_freq_factor: 1,
				high_freq_factor: 4,
			},
		}),
	};
	const tensors = new Map<string, { shape: number[]; values: Float32Array }>();
	function tensor(name: string, shape: number[], seed: number, base = 0) {
		const size = shape.reduce((a, b) => a * b);
		const values = Float32Array.from(
			{ length: size },
			(_, i) => base + (((i * (i + seed + 3) + 13 * seed) % 37) - 18) / 32,
		);
		tensors.set(name, { shape, values });
	}
	const gain = gemma ? 0 : 1;
	tensor("model.embed_tokens.weight", [4, hidden], 1);
	if (type === "qwen3") tensor("lm_head.weight", [4, hidden], 2);
	tensor(lfm ? "model.embedding_norm.weight" : "model.norm.weight", [hidden], 3, gain);
	for (let i = 0; i < layers; i++) {
		const prefix = `model.layers.${i}.`;
		const seed = 19 * i;
		const weight = (name: string, shape: number[], id: number, base = 0) => {
			tensor(`${prefix}${name}.weight`, shape, seed + id, base);
		};
		weight(lfm ? "operator_norm" : "input_layernorm", [hidden], 4, gain);
		weight(lfm ? "ffn_norm" : gemma ? "pre_feedforward_layernorm" : "post_attention_layernorm", [hidden], 5, gain);
		if (gemma) {
			weight("post_attention_layernorm", [hidden], 6);
			weight("post_feedforward_layernorm", [hidden], 7);
		}
		if (lfm && i === 0) {
			weight("conv.in_proj", [3 * hidden, hidden], 20);
			weight("conv.conv", [hidden, 1, 3], 21);
			weight("conv.out_proj", [hidden, hidden], 22);
		} else {
			weight("self_attn.q_proj", [8, hidden], 8);
			weight("self_attn.k_proj", [4, hidden], 9);
			weight("self_attn.v_proj", [4, hidden], 10);
			weight(lfm ? "self_attn.out_proj" : "self_attn.o_proj", [hidden, 8], 11);
			if (lfm || gemma || type === "qwen3") {
				weight(lfm ? "self_attn.q_layernorm" : "self_attn.q_norm", [4], 12, gain);
				weight(lfm ? "self_attn.k_layernorm" : "self_attn.k_norm", [4], 13, gain);
			}
			if (type === "qwen2") {
				tensor(`${prefix}self_attn.q_proj.bias`, [8], seed + 14);
				tensor(`${prefix}self_attn.k_proj.bias`, [4], seed + 15);
				tensor(`${prefix}self_attn.v_proj.bias`, [4], seed + 16);
			}
		}
		weight(lfm ? "feed_forward.w1" : "mlp.gate_proj", [5, hidden], 17);
		weight(lfm ? "feed_forward.w3" : "mlp.up_proj", [5, hidden], 18);
		weight(lfm ? "feed_forward.w2" : "mlp.down_proj", [hidden, 5], 19);
	}
	function lookup(name: string) {
		const data = tensors.get(name);
		if (!data) throw new Error(`Missing tensor ${name}`);
		return data;
	}
	const weights: Checkpoint = {
		has: name => tensors.has(name),
		shape: name => lookup(name).shape,
		get(name, expected) {
			const { shape, values } = lookup(name);
			if (expected && expected.join() !== shape.join()) throw new Error(`Unexpected shape for ${name}`);
			return values.slice();
		},
	};
	return { weights, config };
}

describe("tiny CPU decoder", () => {
	// Reference values computed in float64 over the entire sequence: full causal score
	// matrices, complex rotations of half-head pairs and channel-wise linear convolution.
	const cases = [
		["lfm2", "short-conv history and normalized attention", 1, [0.8332552, 0.63234215, 0.13260697, 0.78505369]],
		["qwen2", "biased GQA spanning multiple KV pages", 26, [0.36397237, 0.46912719, 0.73909244, 0.88402721]],
		["qwen3", "per-head normalization and separate LM head", 1, [0.86588228, -0.29539991, -1.33566071, -0.14462143]],
		["llama", "scaled and interpolated RoPE frequencies", 1, [0.21685105, -0.30307162, -0.09716019, 0.60799927]],
		[
			"gemma3_text",
			"local and full attention with four norms",
			1,
			[-0.20637391, -0.94359041, 0.97522724, -0.01287637],
		],
	] as const;
	for (const [type, behavior, repeats, expected] of cases) {
		it(`${type}: matches ${behavior} and forgets prior tokens after reset`, () => {
			const { config, weights } = fixture(type);
			const engine = new LinearEngine("cpu", "fp32");
			try {
				const decoder = openDecoder(weights, config, engine);
				engine.prepare();
				const ids = [0, 2, 1, 3, 2];
				let logits = decoder.step(ids[0]);
				const first = logits.slice();
				for (let i = 1; i < repeats * ids.length; i++) logits = decoder.step(ids[i % ids.length]);
				for (let i = 0; i < expected.length; i++) expect(logits[i]).toBeCloseTo(expected[i], 4);
				decoder.reset();
				expect(decoder.step(ids[0])).toEqual(first);
			} finally {
				engine.close();
			}
		});
	}

	it("prefill advances both LFM caches like step without overwriting the previous logits", () => {
		const { config, weights } = fixture("lfm2");
		const engine = new LinearEngine("cpu", "fp32");
		try {
			const decoder = openDecoder(weights, config, engine);
			engine.prepare();
			const prompt = [0, 2, 1, 3];
			for (const token of prompt) decoder.step(token);
			const previous = decoder.step(2);
			const expected = previous.slice();
			decoder.reset();
			for (const token of prompt) decoder.prefill(token);
			expect(previous).toEqual(expected);
			expect(decoder.step(2)).toEqual(expected);
		} finally {
			engine.close();
		}
	});
});
