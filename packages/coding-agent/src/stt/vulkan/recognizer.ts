import type { TransducerSttModelSpec } from "../models";
import type * as Recognizer from "../recognizer-types";
import { commonKernels } from "./common";
import commonSource from "./common.slang" with { type: "text" };
import { openSpeechCpu } from "./cpu";
import { Encoder, encoderKernels } from "./encoder";
import encoderSource from "./encoder.slang" with { type: "text" };
import { melFeatures, OnlineFeatures } from "./features";
import { type Dispatch, openSpeechGpu, type SpeechGpu } from "./gpu";
import { Subsample, subsampleKernels } from "./subsample";
import subsampleSource from "./subsample.slang" with { type: "text" };
import { Transducer, transducerKernels } from "./transducer";
import transducerSource from "./transducer.slang" with { type: "text" };
import { SpeechWeights } from "./weights";

const MEL_BINS = 128;
const SAMPLES_PER_FRAME = 160;
const SUBSAMPLING = 8;
const OFFLINE_FRAMES = 3000;
const ONLINE_WINDOW = 25;
const ONLINE_SHIFT = 16;
const ONLINE_HISTORY = 70;

async function readSymbols(file: string, vocabSize: number): Promise<string[]> {
	const lines = (await Bun.file(file).text()).trimEnd().split(/\r?\n/);
	if (lines.length !== vocabSize) throw new Error(`${file}: expected ${vocabSize} symbols, got ${lines.length}`);
	const symbols: string[] = [];
	symbols.length = vocabSize;
	for (const line of lines) {
		const match = /^(\S+)\s+(\d+)$/.exec(line);
		if (!match) throw new Error(`${file}: invalid token entry: ${line}`);
		const id = Number(match[2]);
		if (id >= vocabSize || symbols[id] !== undefined) throw new Error(`${file}: invalid token ID ${id}`);
		const token = match[1]!;
		symbols[id] = token === "<unk>" || token === "<pad>" || token.startsWith("<|") ? "" : token.replace(/^▁/, " ");
	}
	if (symbols[vocabSize - 1] !== "<blk>") throw new Error(`${file}: last token must be <blk>`);
	return symbols;
}

/** One device-resident set of weights and scratch, shared by serialized decodes. */
class SpeechNetwork {
	readonly #staging: Float32Array;

	constructor(
		readonly gpu: SpeechGpu,
		readonly subsample: Subsample,
		readonly encoder: Encoder,
		readonly transducer: Transducer,
		readonly symbols: readonly string[],
		readonly stateOffset: number,
	) {
		this.#staging = gpu.io.subarray(stateOffset, stateOffset + encoder.stateWords + transducer.stateWords);
	}

	#transfer(dispatch: Dispatch, kernel: "loadState" | "saveState"): void {
		const { encoder, transducer, stateOffset } = this;
		if (encoder.stateWords) {
			dispatch(kernel, Math.ceil(encoder.stateWords / 128), 1, 1, encoder.state, stateOffset, encoder.stateWords);
		}
		dispatch(
			kernel,
			Math.ceil(transducer.stateWords / 128),
			1,
			1,
			transducer.state,
			stateOffset + encoder.stateWords,
			transducer.stateWords,
		);
	}

	save(snapshot: Float32Array | undefined): Float32Array {
		this.gpu.run(dispatch => this.#transfer(dispatch, "saveState"));
		if (!snapshot) return this.#staging.slice();
		snapshot.set(this.#staging);
		return snapshot;
	}

	decode(features: Float32Array, cached: number, first: boolean, snapshot?: Float32Array): number[] {
		const { gpu, subsample, encoder, transducer } = this;
		if (first) this.#staging.fill(0);
		else if (snapshot) this.#staging.set(snapshot);
		gpu.io.set(features);
		let rows = 0;
		gpu.run(dispatch => {
			if (first || snapshot) this.#transfer(dispatch, "loadState");
			rows = subsample.record(dispatch, features.length / MEL_BINS);
			encoder.record(dispatch, subsample.output, rows, cached);
		});
		return transducer.decode(gpu, encoder.output, rows, first);
	}
}

class OfflineStream {
	samples?: Float32Array;

	acceptWaveform(audio: { samples: Float32Array }): void {
		this.samples = audio.samples;
	}
}

class OfflineRecognizer implements Recognizer.OfflineRecognizer {
	constructor(readonly network: SpeechNetwork) {}

	createStream(): OfflineStream {
		return new OfflineStream();
	}

	async decodeAsync(stream: OfflineStream): Promise<{ text: string }> {
		const { samples } = stream;
		if (!samples?.length) return { text: "" };
		// Balance long recordings across row-aligned windows so the last window
		// isn't a tiny, independently normalized fragment. Keep the TDT predictor.
		const windows = Math.ceil(samples.length / (OFFLINE_FRAMES * SAMPLES_PER_FRAME));
		const stride = SUBSAMPLING * SAMPLES_PER_FRAME;
		const size = Math.ceil(samples.length / (windows * stride)) * stride;
		let text = "";
		for (let start = 0; start < samples.length; start += size) {
			const chunk = windows === 1 ? samples : samples.subarray(start, start + size);
			const features = melFeatures(chunk, false);
			if (features.length === 0) break;
			for (const id of this.network.decode(features, 0, start === 0)) text += this.network.symbols[id]!;
		}
		return { text: text.trim() };
	}
}

class OnlineStream implements Recognizer.OnlineStream {
	readonly features = new OnlineFeatures();
	snapshot?: Float32Array;
	finished = false;
	frames = 0;
	trailingBlanks = 0;
	text = "";

	acceptWaveform(audio: { samples: Float32Array }): void {
		this.features.push(audio.samples);
	}

	inputFinished(): void {
		this.features.finish();
		this.finished = true;
	}
}

class OnlineRecognizer implements Recognizer.OnlineRecognizer {
	// The worker owns stream lifetimes. A cancelled session must not be kept
	// alive just because its cache is still resident on the device.
	#resident: WeakRef<OnlineStream> | undefined;

	constructor(readonly network: SpeechNetwork) {}

	createStream(): OnlineStream {
		return new OnlineStream();
	}

	isReady(stream: OnlineStream): boolean {
		return stream.features.ready();
	}

	decode(stream: OnlineStream): void {
		const previous = this.#resident?.deref();
		if (previous !== stream) {
			if (previous?.frames && (!previous.finished || previous.features.ready())) {
				previous.snapshot = this.network.save(previous.snapshot);
			}
			this.#resident = undefined;
		}
		const cached = Math.min(stream.frames / SUBSAMPLING, ONLINE_HISTORY);
		const ids = this.network.decode(
			stream.features.next(),
			cached,
			stream.frames === 0,
			previous === stream ? undefined : stream.snapshot,
		);
		if (previous !== stream) this.#resident = new WeakRef(stream);
		stream.frames += ONLINE_SHIFT;
		stream.trailingBlanks = (ids.length ? 0 : stream.trailingBlanks) + this.network.transducer.trailingBlanks;
		for (const id of ids) stream.text += this.network.symbols[id]!;
	}

	getResult(stream: OnlineStream): { text: string } {
		return { text: stream.text };
	}

	isEndpoint(stream: OnlineStream): boolean {
		// In 10 ms frames: 2.4 s silence, 1.2 s after speech, or 20 s total.
		const silence = stream.trailingBlanks * SUBSAMPLING;
		return silence >= 240 || (stream.frames > silence && silence >= 120) || stream.frames >= 2000;
	}

	reset(stream: OnlineStream): void {
		// Start fresh neural state on the next decode, not a fresh waveform:
		// the overlap and any queued frames after this endpoint are still needed.
		stream.frames = 0;
		stream.trailingBlanks = 0;
		stream.text = "";
	}
}

export type SpeechRecognizer =
	| { mode: "online"; recognizer: Recognizer.OnlineRecognizer; device: string }
	| { mode: "offline"; recognizer: Recognizer.OfflineRecognizer; device: string };

/** Load the shipped NeMo transducer graphs once, retaining only device weights and tensor offsets. */
export async function openSpeechRecognizer(
	files: TransducerSttModelSpec["files"],
	online: boolean,
	device: "cpu" | "vulkan" = "vulkan",
): Promise<SpeechRecognizer> {
	const maxFrames = online ? ONLINE_WINDOW : OFFLINE_FRAMES;
	const maxRows = online ? ONLINE_SHIFT / SUBSAMPLING : Math.ceil(maxFrames / SUBSAMPLING);
	const weights = new SpeechWeights();
	const decoder = await weights.load(files.decoder);
	const vocabSize = decoder.graph.initializers.get("prediction.embed.weight_quantized")?.dims[0];
	if (!vocabSize) throw new Error(`${files.decoder}: missing prediction embedding`);
	const symbols = await readSymbols(files.tokens, vocabSize);
	const joiner = await weights.load(files.joiner);
	const enc = await weights.load(files.encoder);
	const subsample = new Subsample(weights, enc, online, maxFrames);
	const encoder = new Encoder(weights, enc, online, maxRows);
	const transducer = new Transducer(weights, decoder, joiner, online, maxRows);
	const stateOffset = Math.max(16384, maxFrames * MEL_BINS);
	const ioWords = stateOffset + encoder.stateWords + transducer.stateWords;
	const packed = weights.finish();
	const gpu =
		device === "cpu"
			? openSpeechCpu(packed, weights.scratchWords, ioWords)
			: openSpeechGpu(
					packed,
					weights.scratchWords,
					ioWords,
					[commonSource, subsampleSource, encoderSource, transducerSource].join("\n"),
					[...commonKernels, ...subsampleKernels, ...encoderKernels, ...transducerKernels],
				);
	const network = new SpeechNetwork(gpu, subsample, encoder, transducer, symbols, stateOffset);
	return online
		? { mode: "online", recognizer: new OnlineRecognizer(network), device: gpu.name }
		: { mode: "offline", recognizer: new OfflineRecognizer(network), device: gpu.name };
}
