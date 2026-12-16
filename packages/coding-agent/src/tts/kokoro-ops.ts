import type { Checkpoint } from "../inference/checkpoint";
import type { Linear, LinearEngine } from "../inference/linear";

interface ConvOptions {
	stride?: number;
	padding?: number;
	dilation?: number;
	transpose?: boolean;
	groups?: number;
	outputPadding?: number;
}

type Styled = (x: Float32Array, style: Float32Array) => Float32Array;

function kernelName(weights: Checkpoint, prefix: string): string {
	return weights.has(`${prefix}.weight_v`) ? `${prefix}.weight_v` : `${prefix}.weight`;
}

// The MLX checkpoint stores the original PyTorch [out, in/group, kernel] or
// [in, out/group, kernel] tensor. Weight norm is over all but the FIRST axis
// in both cases, before we rearrange the taps for a time-major projection.
function kernel(weights: Checkpoint, prefix: string, shape: readonly number[]): Float32Array {
	const name = kernelName(weights, prefix);
	const data = weights.get(name, shape);
	if (!name.endsWith("_v")) {
		if (weights.has(`${prefix}.weight_g`)) throw new Error(`${prefix}: missing weight_v`);
		return data;
	}
	const gain = weights.get(`${prefix}.weight_g`, [shape[0], 1, 1]);
	const width = shape[1] * shape[2];
	for (let row = 0; row < gain.length; row++) {
		const start = row * width;
		let norm = 0;
		for (let i = start; i < start + width; i++) norm += data[i] * data[i];
		if (!(norm > 0)) throw new Error(`${prefix}: invalid weight norm at row ${row}`);
		const scale = gain[row] / Math.sqrt(norm);
		for (let i = start; i < start + width; i++) data[i] *= scale;
	}
	return data;
}

function frameCount(x: Float32Array, channels: number, prefix: string): number {
	if (!x.length || x.length % channels !== 0) throw new Error(`${prefix}: expected frames of ${channels} channels`);
	return x.length / channels;
}

function initialize(y: Float32Array, bias: Float32Array | undefined): void {
	if (bias) {
		for (let i = 0; i < y.length; i += bias.length) y.set(bias, i);
	} else {
		y.fill(0);
	}
}

type Convolve = (x: Float32Array, y: Float32Array) => void;

// A depthwise pool has just three coefficients per channel. Walk contiguous
// channel vectors rather than materializing a block-diagonal weight matrix.
function depthwise(
	weight: Float32Array,
	bias: Float32Array | undefined,
	channels: number,
	taps: number,
	stride: number,
	padding: number,
	dilation: number,
	transpose: boolean,
): Convolve {
	const packed = new Float32Array(weight.length);
	for (let k = 0; k < taps; k++) {
		for (let c = 0; c < channels; c++) packed[k * channels + c] = weight[c * taps + k];
	}
	return (x, y) => {
		initialize(y, bias);
		const frames = (transpose ? x : y).length / channels;
		const limit = (transpose ? y : x).length / channels;
		for (let t = 0; t < frames; t++) {
			for (let k = 0; k < taps; k++) {
				const s = t * stride - padding + k * dilation;
				if (s < 0 || s >= limit) continue;
				const source = (transpose ? t : s) * channels;
				const target = (transpose ? s : t) * channels;
				for (let c = 0; c < channels; c++) y[target + c] += x[source + c] * packed[k * channels + c];
			}
		}
	};
}

// Layers on one engine execute synchronously, so the entire vocoder can
// reuse one bounded window buffer rather than allocate one per projection.
const patchBuffers = new WeakMap<LinearEngine, Float32Array>();

function dense(
	engine: LinearEngine,
	weight: Float32Array,
	bias: Float32Array | undefined,
	shape: readonly number[],
	groups: number,
	stride: number,
	padding: number,
	dilation: number,
	transpose: boolean,
): Convolve {
	const [rows, columns, taps] = shape;
	const width = rows / groups;
	const patchSize = taps * columns;
	const channels = groups * columns;
	if (!transpose && groups === 1 && taps === 1 && stride === 1 && padding === 0) {
		return engine.linear(weight, columns, rows, bias);
	}

	// Forward: gather windows then project. Transpose: project each input ONCE
	// into all its taps then overlap-add, avoiding a zero-inserted input at 10x rate.
	const projections: Linear[] = [];
	for (let g = 0; g < groups; g++) {
		const matrix = new Float32Array(width * patchSize);
		for (let r = 0; r < width; r++) {
			for (let c = 0; c < columns; c++) {
				const start = ((g * width + r) * columns + c) * taps;
				for (let k = 0; k < taps; k++) {
					const offset = k * columns + c;
					matrix[transpose ? offset * width + r : r * patchSize + offset] = weight[start + k];
				}
			}
		}
		projections.push(
			transpose
				? engine.linear(matrix, width, patchSize)
				: engine.linear(matrix, patchSize, width, bias?.subarray(g * width, (g + 1) * width)),
		);
	}

	return (x, y) => {
		if (transpose) initialize(y, bias);
		const flat = transpose ? x : y;
		const signal = transpose ? y : x;
		const frames = flat.length / rows;
		const limit = signal.length / channels;
		// Bound im2col workspace independently of utterance length.
		const batch = Math.min(frames, Math.max(1, Math.floor(262_144 / patchSize)));
		let patches = patchBuffers.get(engine);
		if (!patches || patches.length < batch * patchSize) {
			patches = new Float32Array(batch * patchSize);
			patchBuffers.set(engine, patches);
		}
		const grouped = groups > 1 ? new Float32Array(batch * width) : undefined;
		for (let g = 0; g < groups; g++) {
			for (let base = 0; base < frames; base += batch) {
				const count = Math.min(batch, frames - base);
				const values = grouped?.subarray(0, count * width) ?? flat.subarray(base * rows, (base + count) * rows);
				const windows = patches.subarray(0, count * patchSize);
				if (transpose) {
					if (grouped) {
						for (let i = 0; i < count; i++) {
							const src = (base + i) * rows + g * width;
							for (let j = 0; j < width; j++) values[i * width + j] = flat[src + j];
						}
					}
					projections[g](values, windows);
				}
				for (let i = 0; i < count; i++) {
					const first = (base + i) * stride - padding;
					for (let k = 0; k < taps; k++) {
						const s = first + k * dilation;
						const offset = (i * taps + k) * columns;
						if (s < 0 || s >= limit) {
							if (!transpose) windows.fill(0, offset, offset + columns);
							continue;
						}
						const pos = s * channels + g * columns;
						if (transpose) {
							for (let c = 0; c < columns; c++) signal[pos + c] += windows[offset + c];
						} else {
							for (let c = 0; c < columns; c++) windows[offset + c] = signal[pos + c];
						}
					}
				}
				if (!transpose) {
					projections[g](windows, values);
					if (grouped) {
						for (let i = 0; i < count; i++) {
							const dst = (base + i) * rows + g * width;
							for (let j = 0; j < width; j++) flat[dst + j] = values[i * width + j];
						}
					}
				}
			}
		}
	};
}

export function conv(weights: Checkpoint, engine: LinearEngine, prefix: string, options: ConvOptions = {}): Linear {
	const shape = weights.shape(kernelName(weights, prefix));
	const [rows, columns, taps] = shape;
	const { stride = 1, dilation = 1, groups = 1, transpose = false, outputPadding = 0 } = options;
	const extent = (taps - 1) * dilation;
	const padding = options.padding ?? Math.floor(extent / 2);
	if (shape.length !== 3 || ![...shape, stride, dilation, groups].every(n => Number.isSafeInteger(n) && n > 0)) {
		throw new Error(`${prefix}: invalid convolution shape, stride, dilation or groups`);
	}
	if (rows % groups !== 0) throw new Error(`${prefix}: ${rows} channels not divisible by ${groups} groups`);
	if (
		!Number.isSafeInteger(padding) ||
		padding < 0 ||
		!Number.isSafeInteger(outputPadding) ||
		outputPadding < 0 ||
		outputPadding >= (transpose ? Math.max(stride, dilation) : 1)
	) {
		throw new Error(`${prefix}: invalid convolution padding or outputPadding`);
	}
	const inputs = transpose ? rows : columns * groups;
	const outputs = transpose ? columns * groups : rows;
	const bias = weights.has(`${prefix}.bias`) ? weights.get(`${prefix}.bias`, [outputs]) : undefined;
	const weight = kernel(weights, prefix, shape);
	const run =
		rows === groups && columns === 1
			? depthwise(weight, bias, groups, taps, stride, padding, dilation, transpose)
			: dense(engine, weight, bias, shape, groups, stride, padding, dilation, transpose);
	return (x, out) => {
		const frames = frameCount(x, inputs, prefix);
		const length = transpose
			? (frames - 1) * stride - 2 * padding + extent + outputPadding + 1
			: Math.floor((frames + 2 * padding - extent - 1) / stride) + 1;
		if (length < 1 || (out && out.length !== length * outputs)) throw new Error(`${prefix}: invalid output size`);
		const y = out ?? new Float32Array(length * outputs);
		const overlap =
			x.buffer === y.buffer &&
			x.byteOffset < y.byteOffset + y.byteLength &&
			y.byteOffset < x.byteOffset + x.byteLength;
		run(overlap ? x.slice() : x, y);
		return y;
	};
}

const STYLE_DIM = 128;

export function adaIn(weights: Checkpoint, engine: LinearEngine, prefix: string): Styled {
	const name = `${prefix}.fc.weight`;
	const channels = weights.shape(name)[0] / 2;
	if (!Number.isSafeInteger(channels) || channels < 1) throw new Error(`${prefix}: invalid AdaIN channels`);
	const affine = engine.linear(
		weights.get(name, [2 * channels, STYLE_DIM]),
		STYLE_DIM,
		2 * channels,
		weights.get(`${prefix}.fc.bias`, [2 * channels]),
	);
	const mean = new Float64Array(channels);
	const variance = new Float64Array(channels);
	const params = new Float32Array(2 * channels);
	return (x, style) => {
		const frames = frameCount(x, channels, prefix);
		if (style.length !== STYLE_DIM) throw new Error(`${prefix}: expected ${STYLE_DIM} style values`);
		affine(style, params);
		mean.fill(0);
		variance.fill(0);
		for (let i = 0; i < x.length; i += channels) {
			for (let c = 0; c < channels; c++) mean[c] += x[i + c];
		}
		for (let c = 0; c < channels; c++) mean[c] /= frames;
		for (let i = 0; i < x.length; i += channels) {
			for (let c = 0; c < channels; c++) {
				const d = x[i + c] - mean[c];
				variance[c] += d * d;
			}
		}
		for (let c = 0; c < channels; c++) params[c] = (1 + params[c]) / Math.sqrt(variance[c] / frames + 1e-5);
		const y = new Float32Array(x.length);
		for (let i = 0; i < x.length; i += channels) {
			for (let c = 0; c < channels; c++) y[i + c] = (x[i + c] - mean[c]) * params[c] + params[channels + c];
		}
		return y;
	};
}

function activate(x: Float32Array): void {
	for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] *= 0.2;
}

export function adainBlock(weights: Checkpoint, engine: LinearEngine, prefix: string, upsample: boolean): Styled {
	const inputs = weights.shape(`${prefix}.norm1.fc.weight`)[0] / 2;
	const outputs = weights.shape(`${prefix}.norm2.fc.weight`)[0] / 2;
	const norm1 = adaIn(weights, engine, `${prefix}.norm1`);
	const norm2 = adaIn(weights, engine, `${prefix}.norm2`);
	function layer(name: string, rows: number, columns: number, taps: number, options?: ConvOptions): Linear {
		const key = `${prefix}.${name}`;
		const shape = weights.shape(kernelName(weights, key));
		if (shape[0] !== rows || shape[1] !== columns || shape[2] !== taps)
			throw new Error(`${key}: invalid block shape`);
		return conv(weights, engine, key, options);
	}
	const conv1 = layer("conv1", outputs, inputs, 3);
	const conv2 = layer("conv2", outputs, outputs, 3);
	const shortcut = inputs !== outputs ? layer("conv1x1", outputs, inputs, 1) : undefined;
	const pool = upsample
		? layer("pool", inputs, 1, 3, { transpose: true, stride: 2, groups: inputs, padding: 1, outputPadding: 1 })
		: undefined;
	return (x, style) => {
		const a = norm1(x, style);
		activate(a);
		const b = norm2(conv1(pool ? pool(a) : a), style);
		activate(b);
		const y = conv2(b);
		// Pointwise projection commutes with nearest-neighbor upsampling.
		const skip = shortcut ? shortcut(x) : x;
		for (let i = 0; i < y.length; i += outputs) {
			const base = upsample ? Math.floor(i / (2 * outputs)) * outputs : i;
			for (let c = 0; c < outputs; c++) y[i + c] = (y[i + c] + skip[base + c]) * Math.SQRT1_2;
		}
		return y;
	};
}
