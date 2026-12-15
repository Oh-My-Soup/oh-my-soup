import { linear } from "./common";
import type { Dispatch, SpeechGpu } from "./gpu";
import type { SpeechWeights, Tensors } from "./weights";

export const transducerKernels: readonly string[] = ["predictionEmbed", "predictionLstm", "joinerRelu", "joinerScores"];

const ENCODED = 1024;
const HIDDEN = 640;
const GATES = 4 * HIDDEN;
const GROUPS = Math.ceil(HIDDEN / 128);

interface LstmLayer {
	input: number;
	recurrent: number;
	bias: number;
	state: number;
}

/** NeMo greedy RNNT (live) or token-and-duration transducer (offline). */
export class Transducer {
	readonly state: number;
	readonly stateWords: number;
	/** Blank decisions after the last emission in this call, for the stream's endpoint counter. */
	trailingBlanks = 0;

	readonly #vocabulary: number;
	readonly #durations: number;
	readonly #blocks: number;
	readonly #embedding: number;
	readonly #layers: readonly LstmLayer[];
	readonly #encWeight: number;
	readonly #encBias: number;
	readonly #predWeight: number;
	readonly #predBias: number;
	readonly #outWeight: number;
	readonly #outBias: number;
	readonly #prediction: number;
	readonly #skip: number;
	readonly #encoder: number;
	readonly #vector: number;
	readonly #scratch: number;

	constructor(w: SpeechWeights, decoder: Tensors, joiner: Tensors, online: boolean, maxRows: number) {
		const vocabulary = decoder.graph.initializers.get("prediction.embed.weight_quantized")?.dims[0];
		const layers = decoder.graph.nodes.filter(node => node.op === "DynamicQuantizeLSTM");
		if (!vocabulary || layers.length !== 2) throw new Error("Unsupported NeMo prediction network");
		this.#vocabulary = vocabulary;
		this.#durations = online ? 0 : 5;
		this.#blocks = Math.ceil(vocabulary / 128);
		if (2 * this.#blocks + this.#durations > 16384) throw new Error("NeMo scores exceed speech IO capacity");
		const outputs = vocabulary + this.#durations;
		this.#embedding = decoder.get("prediction.embed.weight", [vocabulary, HIDDEN]);

		// Stream snapshot: [h0, c0, h1, c1, projected prediction, optional TDT carry].
		this.stateWords = (2 * layers.length + 1) * HIDDEN + (online ? 0 : 1);
		this.state = w.alloc(this.stateWords);
		this.#prediction = this.state + 2 * layers.length * HIDDEN;
		this.#skip = this.#prediction + HIDDEN;
		this.#layers = layers.map(({ inputs }, i) => ({
			// DynamicQuantizeLSTM has already transposed ONNX W and R to input-major.
			input: decoder.get(inputs[1].replace(/_quantized$/, ""), [1, HIDDEN, GATES]),
			recurrent: decoder.get(inputs[2].replace(/_quantized$/, ""), [1, HIDDEN, GATES]),
			bias: decoder.get(inputs[3], [1, 2 * GATES]),
			state: this.state + 2 * i * HIDDEN,
		}));
		this.#encWeight = joiner.matrix("/enc/MatMul_", ENCODED, HIDDEN);
		this.#encBias = joiner.get("enc.bias", [HIDDEN]);
		this.#predWeight = joiner.matrix("/pred/MatMul_", HIDDEN, HIDDEN);
		this.#predBias = joiner.get("pred.bias", [HIDDEN]);
		this.#outWeight = joiner.matrix("/joint_net/joint_net.2/MatMul_", HIDDEN, outputs);
		this.#outBias = joiner.get("joint_net.2.bias", [outputs]);
		this.#encoder = w.alloc(maxRows * HIDDEN);
		// Embedding and joint activation, and respectively gates and logits, never overlap in time.
		this.#vector = w.alloc(HIDDEN);
		this.#scratch = w.alloc(Math.max(2 * GATES, outputs));
	}

	#predict(dispatch: Dispatch, token: number): void {
		const initial = token === this.#vocabulary - 1;
		dispatch("predictionEmbed", GROUPS, 1, 1, this.#embedding, token, this.#vector, HIDDEN);
		let src = this.#vector;
		for (const layer of this.#layers) {
			linear(dispatch, src, this.#scratch, layer.input, 1, HIDDEN, GATES);
			if (!initial) linear(dispatch, layer.state, this.#scratch + GATES, layer.recurrent, 1, HIDDEN, GATES);
			dispatch("predictionLstm", GROUPS, 1, 1, this.#scratch, layer.bias, layer.state, HIDDEN, Number(initial));
			src = layer.state;
		}
		linear(dispatch, src, this.#prediction, this.#predWeight, 1, HIDDEN, HIDDEN);
	}

	#join(dispatch: Dispatch, row: number): void {
		const enc = this.#encoder + row * HIDDEN;
		dispatch("joinerRelu", GROUPS, 1, 1, enc, this.#prediction, this.#encBias, this.#predBias, this.#vector, HIDDEN);
		linear(dispatch, this.#vector, this.#scratch, this.#outWeight, 1, HIDDEN, this.#vocabulary + this.#durations);
		dispatch(
			"joinerScores",
			this.#blocks,
			1,
			1,
			this.#scratch,
			this.#outBias,
			this.#vocabulary,
			this.#durations,
			2 * this.#blocks,
		);
	}

	decode(gpu: SpeechGpu, encoded: number, rows: number, first: boolean): number[] {
		const ids: number[] = [];
		this.trailingBlanks = 0;
		const { io } = gpu;
		const blank = this.#vocabulary - 1;
		const online = this.#durations === 0;
		const limit = online ? 10 : 5;
		let pending = first ? blank : -1;
		let row = 0;
		let symbols = 0;
		let projected = false;
		const project = (dispatch: Dispatch) => {
			linear(dispatch, encoded, this.#encoder, this.#encWeight, rows, ENCODED, HIDDEN);
			projected = true;
		};
		if (!online && !first) {
			// A TDT jump can straddle a split in a long utterance. Consume it exactly once.
			io[1] = 0;
			gpu.run(dispatch => {
				project(dispatch);
				dispatch("saveState", 1, 1, 1, this.#skip, 0, 1);
				dispatch("loadState", 1, 1, 1, this.#skip, 1, 1);
			});
			row = io[0];
		}
		const step = (dispatch: Dispatch) => {
			if (!projected) project(dispatch);
			if (pending >= 0) this.#predict(dispatch, pending);
			this.#join(dispatch, row);
		};
		const durations = 2 * this.#blocks;
		while (row < rows) {
			gpu.run(step);
			let best = 0;
			for (let i = 2; i < durations; i += 2) {
				if (io[i] > io[best]) best = i;
			}
			const token = io[best + 1];
			let skip = 0;
			for (let d = 1; d < this.#durations; d++) {
				if (io[durations + d] > io[durations + skip]) skip = d;
			}
			if (token === blank) {
				pending = -1;
				this.trailingBlanks++;
			} else {
				pending = token;
				ids.push(token);
				this.trailingBlanks = 0;
				symbols++;
			}
			if (skip === 0 && (token === blank || symbols === limit)) skip = 1;
			if (skip > 0) symbols = 0;
			row += skip;
		}

		// Consume any final emission so the next chunk can reuse the cached prediction.
		if (pending >= 0 || row > rows) {
			if (row > rows) io[0] = row - rows;
			gpu.run(dispatch => {
				if (pending >= 0) this.#predict(dispatch, pending);
				if (row > rows) dispatch("loadState", 1, 1, 1, this.#skip, 0, 1);
			});
		}
		return ids;
	}
}
