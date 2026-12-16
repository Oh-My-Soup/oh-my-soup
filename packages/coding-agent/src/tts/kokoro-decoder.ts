import type { Checkpoint } from "../inference/checkpoint";
import type { LinearEngine } from "../inference/linear";
import { istft, sineExcitation, stft } from "./kokoro-istft";
import { adaIn, adainBlock, conv } from "./kokoro-ops";

const GENERATOR = "decoder.generator";

function leakyRelu(x: Float32Array, slope: number): Float32Array {
	for (let i = 0; i < x.length; i++) {
		if (x[i] < 0) x[i] *= slope;
	}
	return x;
}

/** One AdaIN → channel-wise Snake → convolution in a generator residual block. */
function snakeConv(
	weights: Checkpoint,
	engine: LinearEngine,
	prefix: string,
	layer: number,
	index: number,
	dilation: number,
) {
	const normalize = adaIn(weights, engine, `${prefix}.adain${layer}.${index}`);
	const alpha = weights.get(`${prefix}.alpha${layer}.${index}`);
	const project = conv(weights, engine, `${prefix}.convs${layer}.${index}`, { dilation });
	return (x: Float32Array, style: Float32Array): Float32Array => {
		const y = normalize(x, style);
		for (let frame = 0; frame < y.length; frame += alpha.length) {
			for (let c = 0; c < alpha.length; c++) {
				const sine = Math.sin(alpha[c] * y[frame + c]);
				y[frame + c] += (sine * sine) / alpha[c];
			}
		}
		return project(y);
	};
}

function residualBlock(weights: Checkpoint, engine: LinearEngine, prefix: string) {
	const layers = [1, 3, 5].map((dilation, index) => ({
		first: snakeConv(weights, engine, prefix, 1, index, dilation),
		second: snakeConv(weights, engine, prefix, 2, index, 1),
	}));
	return (input: Float32Array, style: Float32Array): Float32Array => {
		let x = input;
		for (const { first, second } of layers) {
			const residual = second(first(x, style), style);
			for (let i = 0; i < x.length; i++) residual[i] += x[i];
			x = residual;
		}
		return x;
	};
}

function generatorStage(weights: Checkpoint, engine: LinearEngine, stage: number, stride: number) {
	const upsample = conv(weights, engine, `${GENERATOR}.ups.${stage}`, {
		transpose: true,
		stride,
		padding: stride / 2,
	});
	const source = conv(
		weights,
		engine,
		`${GENERATOR}.noise_convs.${stage}`,
		stage === 0 ? { stride: 6, padding: 3 } : {},
	);
	const condition = residualBlock(weights, engine, `${GENERATOR}.noise_res.${stage}`);
	const branches = Array.from({ length: 3 }, (_, i) =>
		residualBlock(weights, engine, `${GENERATOR}.resblocks.${stage * 3 + i}`),
	);
	return (x: Float32Array, harmonics: Float32Array, style: Float32Array): Float32Array => {
		const mixed = condition(source(harmonics), style);
		const signal = upsample(leakyRelu(x, 0.1));
		// The final stage needs one extra frame for the centered STFT. Fold
		// ReflectionPad1d((1, 0)) into the addition instead of copying signal.
		const pad = stage === 1 ? 128 : 0;
		for (let c = 0; c < pad; c++) mixed[c] += signal[pad + c];
		for (let i = 0; i < signal.length; i++) mixed[pad + i] += signal[i];

		const sum = branches[0](mixed, style);
		for (let branch = 1; branch < branches.length; branch++) {
			const y = branches[branch](mixed, style);
			for (let i = 0; i < sum.length; i++) sum[i] += y[i];
		}
		for (let i = 0; i < sum.length; i++) sum[i] /= branches.length;
		return sum;
	};
}

function openGenerator(weights: Checkpoint, engine: LinearEngine) {
	const mixer = `${GENERATOR}.m_source.l_linear`;
	const merge = engine.linear(weights.get(`${mixer}.weight`, [1, 9]), 9, 1, weights.get(`${mixer}.bias`, [1]));
	const first = generatorStage(weights, engine, 0, 10);
	const second = generatorStage(weights, engine, 1, 6);
	const post = conv(weights, engine, `${GENERATOR}.conv_post`);
	return (x: Float32Array, f0: Float32Array, style: Float32Array): Float32Array => {
		const excitation = merge(sineExcitation(f0));
		for (let i = 0; i < excitation.length; i++) excitation[i] = Math.tanh(excitation[i]);
		const harmonics = stft(excitation);
		const features = second(first(x, harmonics, style), harmonics, style);
		const spectrum = post(leakyRelu(features, 0.01));
		for (let frame = 0; frame < spectrum.length; frame += 22) {
			for (let k = 0; k < 11; k++) {
				spectrum[frame + k] = Math.exp(spectrum[frame + k]);
				spectrum[frame + 11 + k] = Math.sin(spectrum[frame + 11 + k]);
			}
		}
		return istft(spectrum);
	};
}

/** Style-conditioned Kokoro decoder and 24 kHz iSTFTNet vocoder. */
export function openVocoder(weights: Checkpoint, engine: LinearEngine) {
	const pitch = conv(weights, engine, "decoder.F0_conv", { stride: 2 });
	const energy = conv(weights, engine, "decoder.N_conv", { stride: 2 });
	const encode = adainBlock(weights, engine, "decoder.encode", false);
	const skip = conv(weights, engine, "decoder.asr_res.0");
	const decode = Array.from({ length: 4 }, (_, i) => adainBlock(weights, engine, `decoder.decode.${i}`, i === 3));
	const generate = openGenerator(weights, engine);
	return (asr: Float32Array, f0: Float32Array, noise: Float32Array, style: Float32Array): Float32Array => {
		const timbre = style.subarray(0, 128);
		const p = pitch(f0);
		const n = energy(noise);
		const frames = p.length;
		// Reuse the concatenation workspace: [ASR, pitch, energy] for encode,
		// then [hidden, ASR skip, pitch, energy] for each decoder block.
		const input = new Float32Array(frames * 1090);
		for (let t = 0; t < frames; t++) {
			for (let c = 0; c < 512; c++) input[t * 514 + c] = asr[t * 512 + c];
			input[t * 514 + 512] = p[t];
			input[t * 514 + 513] = n[t];
		}
		let x = encode(input.subarray(0, frames * 514), timbre);
		const residual = skip(asr);
		for (let t = 0; t < frames; t++) {
			for (let c = 0; c < 64; c++) input[t * 1090 + 1024 + c] = residual[t * 64 + c];
			input[t * 1090 + 1088] = p[t];
			input[t * 1090 + 1089] = n[t];
		}
		for (const block of decode) {
			for (let t = 0; t < frames; t++) {
				for (let c = 0; c < 1024; c++) input[t * 1090 + c] = x[t * 1024 + c];
			}
			x = block(input, timbre);
		}
		return generate(x, f0, timbre);
	};
}
