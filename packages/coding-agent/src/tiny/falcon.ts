import type { Checkpoint } from "../inference/checkpoint";
import type { LinearEngine } from "../inference/linear";
import { openDecoderAttention, openDecoderVocabulary, rmsNorm, stackProjections } from "./decoder-attention";

function silu(x: number): number {
	return x / (1 + Math.exp(-x));
}

function scale(x: Float32Array, factor: number, start = 0, end = x.length): void {
	if (factor === 1) return;
	for (let i = start; i < end; i++) x[i] *= factor;
}

/** One Falcon-H1 Mamba2 layer. Consumes the packed [z, x, B, C, dt] projection in place. */
export function openFalconMixer({
	headDim,
	stateDim,
	groups,
	convWeight,
	convBias,
	aLog,
	d,
	dtBias,
	multipliers,
}: {
	headDim: number;
	stateDim: number;
	groups: number;
	convWeight: Float32Array;
	convBias: Float32Array;
	aLog: Float32Array;
	d: Float32Array;
	dtBias: Float32Array;
	multipliers: readonly number[];
}) {
	const heads = aLog.length;
	const headsPerGroup = heads / groups;
	const width = heads * headDim;
	const bOffset = 2 * width;
	const cOffset = bOffset + groups * stateDim;
	const dtOffset = cOffset + groups * stateDim;
	const channels = dtOffset - width;
	const kernel = convWeight.length / channels;
	const history = new Float32Array(convWeight.length);
	const state = new Float32Array(width * stateDim);
	const [zScale, xScale, bScale, cScale, dtScale] = multipliers;
	const a = aLog.map(log => -Math.exp(log));
	let cursor = 0;

	return {
		reset(): void {
			history.fill(0);
			state.fill(0);
			cursor = 0;
		},
		step(projected: Float32Array, out: Float32Array): void {
			scale(projected, zScale, 0, width);
			scale(projected, xScale, width, bOffset);
			scale(projected, bScale, bOffset, cOffset);
			scale(projected, cScale, cOffset, dtOffset);
			scale(projected, dtScale, dtOffset);

			// Only x, B and C pass through the causal depthwise convolution. The last tap sees this token.
			const oldest = (cursor + 1) % kernel;
			for (let ch = 0; ch < channels; ch++) {
				const base = ch * kernel;
				history[base + cursor] = projected[width + ch];
				let value = convBias[ch];
				let slot = oldest;
				for (let tap = 0; tap < kernel; tap++) {
					value += convWeight[base + tap] * history[base + slot];
					if (++slot === kernel) slot = 0;
				}
				projected[width + ch] = silu(value);
			}
			cursor = oldest;

			// Each head has scalar dynamics and a D skip; its channels share B/C but have independent state.
			for (let h = 0; h < heads; h++) {
				const groupOffset = Math.floor(h / headsPerGroup) * stateDim;
				const b = bOffset + groupOffset;
				const c = cOffset + groupOffset;
				const raw = projected[dtOffset + h] + dtBias[h];
				const dt = raw > 20 ? raw : Math.log1p(Math.exp(raw));
				const decay = Math.exp(dt * a[h]);
				for (let i = h * headDim; i < (h + 1) * headDim; i++) {
					const x = projected[width + i];
					const drive = x * dt;
					const base = i * stateDim;
					let y = d[h] * x;
					for (let j = 0; j < stateDim; j++) {
						const next = decay * state[base + j] + drive * projected[b + j];
						state[base + j] = next;
						y += next * projected[c + j];
					}
					out[i] = y * silu(projected[i]);
				}
			}
		},
	};
}

/** Parallel Mamba2 and grouped-query attention, followed by a single residual SwiGLU block. */
export function openFalcon(weights: Checkpoint, config: Record<string, unknown>, engine: LinearEngine) {
	const hidden = Number(config.hidden_size);
	const vocab = Number(config.vocab_size);
	const ff = Number(config.intermediate_size);
	const epsilon = Number(config.rms_norm_eps);
	const heads = Number(config.mamba_n_heads);
	const headDim = Number(config.mamba_d_head);
	const width = Number(config.mamba_d_ssm);
	const groups = Number(config.mamba_n_groups);
	const stateDim = Number(config.mamba_d_state);
	const kernel = Number(config.mamba_d_conv);
	const channels = width + 2 * groups * stateDim;
	const packed = width + channels + heads;
	if (width !== heads * headDim || heads % groups !== 0 || config.mamba_rms_norm) {
		throw new Error("Unsupported Falcon-H1 mixer configuration");
	}
	const embeddingScale = Number(config.embedding_multiplier ?? 1);
	const logitsScale = Number(config.lm_head_multiplier ?? 1);
	const attentionIn = Number(config.attention_in_multiplier ?? 1);
	const attentionOut = Number(config.attention_out_multiplier ?? 1);
	const ssmIn = Number(config.ssm_in_multiplier ?? 1);
	const ssmOut = Number(config.ssm_out_multiplier ?? 1);
	const multipliers = (config.ssm_multipliers ?? [1, 1, 1, 1, 1]) as number[];
	const [gateScale, downScale] = (config.mlp_multipliers ?? [1, 1]) as number[];
	const openAttention = openDecoderAttention(config, epsilon);
	const layers = Array.from({ length: Number(config.num_hidden_layers) }, (_, i) => {
		const layer = `model.layers.${i}`;
		const mixer = `${layer}.mamba`;
		const mlp = `${layer}.feed_forward`;
		return {
			inputNorm: weights.get(`${layer}.input_layernorm.weight`, [hidden]),
			attend: openAttention(weights, engine, layer, i),
			inProj: engine.linear(weights.get(`${mixer}.in_proj.weight`, [packed, hidden]), hidden, packed),
			mixer: openFalconMixer({
				headDim,
				stateDim,
				groups,
				convWeight: weights.get(`${mixer}.conv1d.weight`, [channels, 1, kernel]),
				convBias: weights.get(`${mixer}.conv1d.bias`, [channels]),
				aLog: weights.get(`${mixer}.A_log`, [heads]),
				d: weights.get(`${mixer}.D`, [heads]),
				dtBias: weights.get(`${mixer}.dt_bias`, [heads]),
				multipliers,
			}),
			outProj: engine.linear(weights.get(`${mixer}.out_proj.weight`, [hidden, width]), width, hidden),
			ffNorm: weights.get(`${layer}.pre_ff_layernorm.weight`, [hidden]),
			gateUp: stackProjections(
				weights,
				engine,
				hidden,
				[
					[`${mlp}.gate_proj`, ff],
					[`${mlp}.up_proj`, ff],
				],
				false,
			),
			down: engine.linear(weights.get(`${mlp}.down_proj.weight`, [hidden, ff]), ff, hidden),
		};
	});
	const finalNorm = weights.get("model.final_layernorm.weight", [hidden]);
	const { embed, head } = openDecoderVocabulary(weights, engine, hidden, vocab);
	const residual = new Float32Array(hidden);
	const normalized = new Float32Array(hidden);
	const attention = new Float32Array(hidden);
	const mixed = new Float32Array(hidden);
	const projected = new Float32Array(packed);
	const scan = new Float32Array(width);
	const gateUp = new Float32Array(ff * 2);
	const gated = gateUp.subarray(0, ff);
	const logits = new Float32Array(vocab);
	let position = 0;

	function advance(token: number): void {
		embed(token, residual);
		scale(residual, embeddingScale);
		for (const layer of layers) {
			rmsNorm(residual, normalized, layer.inputNorm, epsilon);
			// Both branches see the same pre-norm input, not the other's residual.
			if (ssmIn === 1) layer.inProj(normalized, projected);
			else {
				for (let i = 0; i < hidden; i++) mixed[i] = normalized[i] * ssmIn;
				layer.inProj(mixed, projected);
			}
			layer.mixer.step(projected, scan);
			layer.outProj(scan, mixed);
			scale(normalized, attentionIn);
			layer.attend(normalized, attention, position);
			for (let i = 0; i < hidden; i++) residual[i] += mixed[i] * ssmOut + attention[i] * attentionOut;

			rmsNorm(residual, normalized, layer.ffNorm, epsilon);
			layer.gateUp(normalized, gateUp);
			for (let i = 0; i < ff; i++) gated[i] = silu(gateUp[i] * gateScale) * gateUp[ff + i];
			layer.down(gated, mixed);
			for (let i = 0; i < hidden; i++) residual[i] += mixed[i] * downScale;
		}
		position++;
	}

	return {
		reset(): void {
			// Attention overwrites each KV slot before reading the prefix through position.
			position = 0;
			for (const layer of layers) layer.mixer.reset();
		},
		prefill: advance,
		step(token: number): Float32Array {
			advance(token);
			rmsNorm(residual, normalized, finalNorm, epsilon);
			head(normalized, logits);
			scale(logits, logitsScale);
			return logits;
		},
	};
}
