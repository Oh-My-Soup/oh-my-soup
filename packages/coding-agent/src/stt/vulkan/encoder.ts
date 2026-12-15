import { linear } from "./common";
import type { Dispatch } from "./gpu";
import type { SpeechWeights, Tensors } from "./weights";

export const encoderKernels: readonly string[] = [
	"encPositions",
	"encNorm",
	"encSilu",
	"encAttention",
	"encGlu",
	"encDepth",
	"encCommit",
];

const LAYERS = 24;
const HEADS = 8;
const WIDTH = HEADS * 128;
const FFN = 4 * WIDTH;
const HISTORY = 70;
const TAPS = 9;
const STATE_STRIDE = (2 * HISTORY + TAPS - 1) * WIDTH;

interface Norm {
	readonly gamma: number;
	readonly beta: number;
}

interface FeedForward {
	readonly norm: Norm;
	readonly up: number;
	readonly down: number;
}

interface Layer {
	readonly ff1: FeedForward;
	readonly attention: Norm;
	readonly query: number;
	readonly key: number;
	readonly value: number;
	readonly pos: number;
	readonly biasU: number;
	readonly biasV: number;
	readonly out: number;
	readonly convolution: Norm;
	readonly pointwise1: number;
	readonly depthwise: number;
	readonly bias: number;
	readonly depthNorm?: Norm;
	readonly pointwise2: number;
	readonly ff2: FeedForward;
	readonly output: Norm;
	readonly positions: number;
}

// These parameters use direct float loads in the shader, not packed matrix loads.
function dense(enc: Tensors, name: string, shape: readonly number[]): number {
	if (enc.graph.initializers.get(name)?.dataType !== 1) throw new Error(`Expected float32 encoder tensor: ${name}`);
	return enc.get(name, shape);
}

function loadLayer(enc: Tensors, index: number, online: boolean, positions: number): Layer {
	const layer = `layers.${index}`;
	const norm = (name: string): Norm => ({
		gamma: dense(enc, `${layer}.${name}.weight`, [WIDTH]),
		beta: dense(enc, `${layer}.${name}.bias`, [WIDTH]),
	});
	const ff = (name: string): FeedForward => ({
		norm: norm(`norm_${name}`),
		up: enc.matrix(`/${layer}/${name}/linear1/MatMul_`, WIDTH, FFN),
		down: enc.matrix(`/${layer}/${name}/linear2/MatMul_`, FFN, WIDTH),
	});
	const attention = (name: string): number => enc.matrix(`/${layer}/self_attn/linear_${name}/MatMul_`, WIDTH, WIDTH);
	const shape = [WIDTH, 1, TAPS];
	let depthwise: number;
	let bias = 0;
	if (online) {
		depthwise = enc.get(`${layer}.conv.depthwise_conv.weight`, shape);
	} else {
		// Folding BatchNorm gives these tensors anonymous onnx::Conv_* names.
		const output = `/${layer}/conv/depthwise_conv/Conv_output_0`;
		const conv = enc.graph.nodes.find(node => node.op === "Conv" && node.output === output);
		if (!conv) throw new Error(`Missing depthwise convolution: ${layer}`);
		depthwise = dense(enc, conv.inputs[1], shape);
		bias = dense(enc, conv.inputs[2], [WIDTH]);
	}
	return {
		ff1: ff("feed_forward1"),
		attention: norm("norm_self_att"),
		query: attention("q"),
		key: attention("k"),
		value: attention("v"),
		pos: attention("pos"),
		biasU: dense(enc, `${layer}.self_attn.pos_bias_u`, [HEADS, WIDTH / HEADS]),
		biasV: dense(enc, `${layer}.self_attn.pos_bias_v`, [HEADS, WIDTH / HEADS]),
		out: attention("out"),
		convolution: norm("norm_conv"),
		pointwise1: enc.get(`${layer}.conv.pointwise_conv1.weight`, [2 * WIDTH, WIDTH, 1]),
		depthwise,
		bias,
		depthNorm: online ? norm("conv.batch_norm") : undefined,
		pointwise2: enc.get(`${layer}.conv.pointwise_conv2.weight`, [WIDTH, WIDTH, 1]),
		ff2: ff("feed_forward2"),
		output: norm("norm_out"),
		positions,
	};
}

const HALF_STEP = 1;
const FULL_STEP = 2;
const WITH_SILU = 3;

function normalize(
	dispatch: Dispatch,
	rows: number,
	src: number,
	dst: number,
	norm: Norm,
	mode = 0,
	update = 0,
	residual = 0,
): void {
	dispatch("encNorm", rows, 1, 1, src, dst, norm.gamma, norm.beta, mode, update, residual);
}

/** FastConformer stack between the subsampler and the transducer's encoder projection. */
export class Encoder {
	readonly output: number;
	readonly state: number;
	readonly stateWords: number;
	readonly #layers: readonly Layer[];
	readonly #history: number;
	readonly #cursors: number;
	readonly #staging: number;
	readonly #words: number;
	readonly #norm: number;
	readonly #delta: number;
	readonly #wide: number;
	readonly #zero: number;
	#positionRows = 0;

	constructor(w: SpeechWeights, enc: Tensors, online: boolean, maxRows: number) {
		this.#history = online ? HISTORY : 0;
		if (maxRows + this.#history > 384) throw new Error("Sequence exceeds FastConformer attention capacity");
		this.#words = maxRows * WIDTH;
		this.output = w.alloc(this.#words);
		this.#norm = w.alloc(this.#words);
		this.#delta = w.alloc(this.#words);

		// Position projections depend only on distance and weights, never the stream.
		// Reserve [1-maxRows, history+maxRows-1], filling it lazily on the GPU.
		this.#zero = maxRows - 1;
		const positionWords = (2 * maxRows - 1 + this.#history) * WIDTH;
		this.#wide = w.alloc(Math.max(positionWords, maxRows * FFN));
		this.#layers = Array.from({ length: LAYERS }, (_, i) => loadLayer(enc, i, online, w.alloc(positionWords)));

		// Store projected K/V instead of reprojecting 70 previous rows on every
		// chunk. Only these rings, GLU history and their cursors survive a switch.
		this.stateWords = online ? LAYERS * (STATE_STRIDE + 1) : 0;
		this.state = online ? w.alloc(this.stateWords) : 0;
		this.#cursors = this.state + LAYERS * STATE_STRIDE;
		// Offline, Q/K/V fit in the FFN workspace, as do pointwise1 and GLU.
		this.#staging = online ? w.alloc(LAYERS * 3 * this.#words) : this.#wide + this.#words;
	}

	#projectPositions(dispatch: Dispatch, distance: number, count: number): void {
		const start = this.#zero + distance;
		dispatch("encPositions", WIDTH / 256, count, 1, this.#wide, start, this.#zero);
		for (const layer of this.#layers) {
			linear(dispatch, this.#wide, layer.positions + start * WIDTH, layer.pos, count, WIDTH, WIDTH);
		}
	}

	#positions(dispatch: Dispatch, rows: number): void {
		const previous = this.#positionRows;
		if (rows <= previous) return;
		if (previous === 0) {
			this.#projectPositions(dispatch, 1 - rows, 2 * rows - 1 + this.#history);
		} else {
			// A longer utterance needs only the two new ends of the table.
			this.#projectPositions(dispatch, 1 - rows, rows - previous);
			this.#projectPositions(dispatch, previous + this.#history, rows - previous);
		}
		this.#positionRows = rows;
	}

	#feedForward(dispatch: Dispatch, rows: number, ff: FeedForward): void {
		linear(dispatch, this.#norm, this.#wide, ff.up, rows, WIDTH, FFN);
		dispatch("encSilu", (rows * FFN) / 128, 1, 1, this.#wide);
		linear(dispatch, this.#wide, this.#delta, ff.down, rows, FFN, WIDTH);
	}

	record(dispatch: Dispatch, input: number, rows: number, cached: number): void {
		this.#positions(dispatch, rows);
		const norm = this.#norm;
		const delta = this.#delta;
		const residual = this.output;
		const query = this.#wide;
		let src = input;
		for (let i = 0; i < this.#layers.length; ++i) {
			const layer = this.#layers[i];
			const state = this.state + i * STATE_STRIDE;
			const cursor = this.#history ? this.#cursors + i : 0;
			const key = this.#staging + (this.#history ? i * 3 * this.#words : 0);
			const value = key + this.#words;
			const glu = value + this.#words;

			normalize(dispatch, rows, src, norm, layer.ff1.norm);
			this.#feedForward(dispatch, rows, layer.ff1);
			normalize(dispatch, rows, src, norm, layer.attention, HALF_STEP, delta, residual);
			linear(dispatch, norm, query, layer.query, rows, WIDTH, WIDTH);
			linear(dispatch, norm, key, layer.key, rows, WIDTH, WIDTH);
			linear(dispatch, norm, value, layer.value, rows, WIDTH, WIDTH);
			dispatch(
				"encAttention",
				HEADS,
				rows,
				1,
				query,
				key,
				value,
				layer.positions + (this.#zero + 1 - rows) * WIDTH,
				layer.biasU,
				layer.biasV,
				cached,
				rows,
				state,
				cursor,
			);
			linear(dispatch, query, delta, layer.out, rows, WIDTH, WIDTH);

			normalize(dispatch, rows, residual, norm, layer.convolution, FULL_STEP, delta, residual);
			linear(dispatch, norm, this.#wide, layer.pointwise1, rows, WIDTH, 2 * WIDTH, true);
			dispatch("encGlu", WIDTH / 128, rows, 1, this.#wide, glu);
			dispatch("encDepth", WIDTH / 128, rows, 1, glu, norm, layer.depthwise, layer.bias, rows, state, cursor);
			if (layer.depthNorm) normalize(dispatch, rows, norm, norm, layer.depthNorm, WITH_SILU);
			linear(dispatch, norm, delta, layer.pointwise2, rows, WIDTH, WIDTH, true);

			normalize(dispatch, rows, residual, norm, layer.ff2.norm, FULL_STEP, delta, residual);
			this.#feedForward(dispatch, rows, layer.ff2);
			normalize(dispatch, rows, residual, residual, layer.output, HALF_STEP, delta, residual);
			src = residual;
		}
		if (this.#history)
			dispatch("encCommit", LAYERS, 1, 1, this.#staging, this.state, this.#cursors, rows, this.#words);
	}
}
