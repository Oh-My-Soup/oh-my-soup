import { linear } from "./common";
import type { Dispatch } from "./gpu";
import type { SpeechWeights, Tensors } from "./weights";

export const subsampleKernels: readonly string[] = [
	"subsampleFront",
	"subsampleDepth",
	"subsampleFlatten",
	"subsampleBias",
];

const CHANNELS = 256;
const HIDDEN = 1024;

interface Convolution {
	readonly kernel: number;
	readonly bias: number;
}

function convolution(enc: Tensors, index: 0 | 2 | 3 | 5 | 6): Convolution {
	const name = `pre_encode.conv.${index}`;
	const pointwise = index === 3 || index === 6;
	return {
		kernel: enc.get(`${name}.weight`, pointwise ? [CHANNELS, CHANNELS, 1, 1] : [CHANNELS, 1, 3, 3]),
		bias: enc.get(`${name}.bias`, [CHANNELS]),
	};
}

// Every 3x3 stride-2 convolution pads one trailing cell on both axes.
function stride(size: number, leadingPad: number): number {
	return Math.floor((size + leadingPad) / 2);
}

export class Subsample {
	readonly output: number;
	readonly #depth: number;
	readonly #pad: number;
	readonly #drop: number;
	readonly #bins1: number;
	readonly #bins2: number;
	readonly #bins3: number;
	readonly #conv0: Convolution;
	readonly #conv2: Convolution;
	readonly #conv3: Convolution;
	readonly #conv5: Convolution;
	readonly #conv6: Convolution;
	readonly #projection: number;
	readonly #bias: number;

	constructor(w: SpeechWeights, enc: Tensors, online: boolean, maxFrames: number) {
		// Nemotron's explicit Pad is [2,1] for frequency as well as time:
		// 128 -> 65 -> 33 -> 17 bins, not Parakeet's 64 -> 32 -> 16.
		this.#pad = online ? 2 : 1;
		this.#drop = online ? 2 : 0;
		this.#bins1 = stride(128, this.#pad);
		this.#bins2 = stride(this.#bins1, this.#pad);
		this.#bins3 = stride(this.#bins2, this.#pad);
		this.#conv0 = convolution(enc, 0);
		this.#conv2 = convolution(enc, 2);
		this.#conv3 = convolution(enc, 3);
		this.#conv5 = convolution(enc, 5);
		this.#conv6 = convolution(enc, 6);
		this.#projection = enc.matrix("/pre_encode/out/MatMul_", CHANNELS * this.#bins3, HIDDEN);
		this.#bias = enc.get("pre_encode.out.bias", [HIDDEN]);

		// Ping-pong between depthwise and pointwise results. The last linear
		// reuses the pointwise buffer for its smaller [rows, hidden] result.
		const maxRows2 = stride(stride(maxFrames, this.#pad), this.#pad) - this.#drop;
		const words = maxRows2 * this.#bins2 * CHANNELS;
		this.#depth = w.alloc(words);
		this.output = w.alloc(words);
	}

	record(dispatch: Dispatch, frames: number): number {
		const rows1 = stride(frames, this.#pad);
		const rows2 = stride(rows1, this.#pad);
		// Streaming Slice(axis=1, start=2) keeps rows 2,3 of 25 -> 13 -> 7 -> 4.
		// Their earliest conv 2 input is row 2*2-2, so omit two rows there too.
		const kept2 = rows2 - this.#drop;
		const rows = stride(rows2, this.#pad) - this.#drop;
		if (rows === 0) return 0;
		dispatch(
			"subsampleFront",
			CHANNELS / 8,
			Math.ceil(this.#bins2 / 4),
			Math.ceil(kept2 / 4),
			this.#depth,
			this.#conv0.kernel,
			this.#conv0.bias,
			this.#conv2.kernel,
			this.#conv2.bias,
			frames,
			rows1,
			this.#bins1,
			kept2,
			this.#bins2,
			this.#pad,
			this.#drop,
		);
		// ONNX 1x1 kernels are [out, in, 1, 1]; the spatial grid is the batch.
		linear(dispatch, this.#depth, this.output, this.#conv3.kernel, kept2 * this.#bins2, CHANNELS, CHANNELS, true);
		dispatch(
			"subsampleDepth",
			CHANNELS / 128,
			this.#bins3,
			rows,
			this.output,
			this.#depth,
			this.#conv3.bias,
			this.#conv5.kernel,
			this.#conv5.bias,
			kept2,
			this.#bins2,
			this.#bins3,
			this.#pad,
			this.#drop,
		);
		linear(dispatch, this.#depth, this.output, this.#conv6.kernel, rows * this.#bins3, CHANNELS, CHANNELS, true);
		dispatch("subsampleFlatten", CHANNELS / 32, rows, 1, this.output, this.#depth, this.#conv6.bias, this.#bins3);
		linear(dispatch, this.#depth, this.output, this.#projection, rows, CHANNELS * this.#bins3, HIDDEN);
		dispatch("subsampleBias", HIDDEN / 128, rows, 1, this.output, this.#bias);
		return rows;
	}
}
