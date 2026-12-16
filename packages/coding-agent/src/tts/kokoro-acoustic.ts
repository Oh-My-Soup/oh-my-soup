import type { Checkpoint } from "../inference/checkpoint";
import type { Linear, LinearEngine } from "../inference/linear";
import { kokoroLinear, layerNorm, openKokoroBert } from "./kokoro-bert";
import { openBiLstm, sigmoid } from "./kokoro-lstm";
import { adainBlock, conv } from "./kokoro-ops";

const CHANNELS = 512;
const STYLE = 128;
const STYLED = CHANNELS + STYLE;
const BINS = 50;

/** Exclusive frame boundaries, including the leading zero. No dense token-by-frame alignment matrix. */
export function predictDurations(logits: Float32Array, speed: number): Uint32Array {
	const offsets = new Uint32Array(logits.length / BINS + 1);
	for (let token = 0; token < offsets.length - 1; token++) {
		let sum = 0;
		for (let j = 0; j < BINS; j++) sum += sigmoid(logits[token * BINS + j]);
		const duration = Math.fround(sum / speed);
		// Match round-to-nearest-even at half frames, then keep at least one frame per token.
		const lower = Math.floor(duration);
		const rounded = duration - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(duration);
		offsets[token + 1] = offsets[token] + Math.max(1, rounded);
	}
	return offsets;
}

function openTextEncoder(weights: Checkpoint, engine: LinearEngine) {
	const embedding = weights.get("text_encoder.embedding.weight", [178, CHANNELS]);
	const blocks: { convolve: Linear; gamma: Float32Array; beta: Float32Array }[] = [];
	for (let i = 0; i < 3; i++) {
		const prefix = `text_encoder.cnn.${i}`;
		blocks.push({
			convolve: conv(weights, engine, `${prefix}.0`),
			gamma: weights.get(`${prefix}.1.gamma`, [CHANNELS]),
			beta: weights.get(`${prefix}.1.beta`, [CHANNELS]),
		});
	}
	const lstm = openBiLstm(weights, engine, "text_encoder.lstm", CHANNELS);
	return (ids: readonly number[], offsets: Uint32Array): Float32Array => {
		let x = new Float32Array(ids.length * CHANNELS);
		let scratch = new Float32Array(x.length);
		for (let t = 0; t < ids.length; t++) {
			const start = ids[t] * CHANNELS;
			x.set(embedding.subarray(start, start + CHANNELS), t * CHANNELS);
		}
		for (const block of blocks) {
			block.convolve(x, scratch);
			layerNorm(scratch, block.gamma, block.beta, 1e-5);
			for (let i = 0; i < scratch.length; i++) if (scratch[i] < 0) scratch[i] *= 0.2;
			const previous = x;
			x = scratch;
			scratch = previous;
		}
		// Unlike the prosody branch, this LSTM runs at token rate and expands only its outputs.
		const text = lstm(x);
		const asr = new Float32Array(offsets[ids.length] * CHANNELS);
		for (let t = 0; t < ids.length; t++) {
			const row = text.subarray(t * CHANNELS, (t + 1) * CHANNELS);
			for (let frame = offsets[t]; frame < offsets[t + 1]; frame++) asr.set(row, frame * CHANNELS);
		}
		return asr;
	};
}

function openDurationEncoder(weights: Checkpoint, engine: LinearEngine) {
	const bert = openKokoroBert(weights, engine);
	const layers: { lstm: (x: Float32Array) => Float32Array; affine: Linear }[] = [];
	for (let i = 0; i < 6; i += 2) {
		const prefix = "predictor.text_encoder.lstms";
		layers.push({
			lstm: openBiLstm(weights, engine, `${prefix}.${i}`, STYLED),
			affine: kokoroLinear(weights, engine, `${prefix}.${i + 1}.fc`, STYLE, 2 * CHANNELS),
		});
	}
	return (ids: readonly number[], style: Float32Array): Float32Array => {
		const features = bert(ids);
		const styled = new Float32Array(ids.length * STYLED);
		for (let t = 0; t < ids.length; t++) {
			styled.set(features.subarray(t * CHANNELS, (t + 1) * CHANNELS), t * STYLED);
			styled.set(style, t * STYLED + CHANNELS);
		}
		for (const layer of layers) {
			const x = layer.lstm(styled);
			const params = layer.affine(style);
			const gamma = params.subarray(0, CHANNELS);
			for (let j = 0; j < CHANNELS; j++) gamma[j] += 1;
			layerNorm(x, gamma, params.subarray(CHANNELS), 1e-5);
			// Each recurrent layer receives the same style tail, including the final duration and shared LSTMs.
			for (let t = 0; t < ids.length; t++) styled.set(x.subarray(t * CHANNELS, (t + 1) * CHANNELS), t * STYLED);
		}
		return styled;
	};
}

function openPredictor(weights: Checkpoint, engine: LinearEngine, prefix: string) {
	const blocks = [
		adainBlock(weights, engine, `${prefix}.0`, false),
		adainBlock(weights, engine, `${prefix}.1`, true),
		adainBlock(weights, engine, `${prefix}.2`, false),
	];
	const project = conv(weights, engine, `${prefix}_proj`);
	return (x: Float32Array, style: Float32Array): Float32Array => {
		for (const block of blocks) x = block(x, style);
		return project(x);
	};
}

export function openAcoustic(weights: Checkpoint, engine: LinearEngine) {
	const encode = openDurationEncoder(weights, engine);
	const duration = openBiLstm(weights, engine, "predictor.lstm", STYLED);
	const project = kokoroLinear(weights, engine, "predictor.duration_proj.linear_layer", CHANNELS, BINS);
	const shared = openBiLstm(weights, engine, "predictor.shared", STYLED);
	const pitch = openPredictor(weights, engine, "predictor.F0");
	const energy = openPredictor(weights, engine, "predictor.N");
	const text = openTextEncoder(weights, engine);

	return (ids: readonly number[], style: Float32Array, speed: number) => {
		const prosody = style.subarray(STYLE);
		const encoded = encode(ids, prosody);
		const offsets = predictDurations(project(duration(encoded)), speed);
		const frames = shared(encoded, offsets);
		const f0 = pitch(frames, prosody);
		const noise = energy(frames, prosody);
		return { asr: text(ids, offsets), f0, noise };
	};
}
