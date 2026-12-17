import * as path from "node:path";
import { getTinyModelsCacheDir } from "@oh-my-soup/pi-utils";
import type { TinyModelDtype } from "../tiny/dtype";

/** On-device model families, each with CPU and Vulkan execution. */
export type SttEngine = "whisper" | "transducer";

interface SttModelBase {
	/** Canonical catalog model id sent over the worker protocol. */
	key: string;
	engine: SttEngine;
	/** Hugging Face repository containing the model weights and tokenizer. */
	repo: string;
	/** English-only checkpoints do not accept a source language. */
	englishOnly: boolean;
	label: string;
	description: string;
	/** Approximate on-disk download size for the shipped weights (UI hint). */
	sizeHint: string;
}

export interface WhisperSttModelSpec extends SttModelBase {
	engine: "whisper";
	/** Inference precision unless overridden by `PI_TINY_DTYPE` / `providers.tinyModelDtype`. */
	dtype: TinyModelDtype;
}

export interface TransducerSttModelSpec extends SttModelBase {
	engine: "transducer";
	/** Recognizer API: offline utterance decoding or native online streaming. */
	mode: "offline" | "online";
	/** Model files (relative to the repo root) fetched into the local cache. */
	files: { encoder: string; decoder: string; joiner: string; tokens: string };
}

export type SttModelSpec = WhisperSttModelSpec | TransducerSttModelSpec;

/** Local cache directory holding a model's files. */
export function sttModelCacheDir(spec: SttModelSpec): string {
	return path.join(getTinyModelsCacheDir(), spec.repo);
}

/** Stable settings keys for the models loaded lazily by the speech worker. */
export const STT_MODELS = [
	{
		key: "whisper-base",
		engine: "whisper",
		repo: "openai/whisper-base",
		dtype: "q8",
		englishOnly: false,
		label: "Fast (Whisper base)",
		description: "Whisper base, multilingual. Smallest + fastest; lowest accuracy. Best for low-resource machines.",
		sizeHint: "~290 MB",
	},
	{
		key: "whisper-small",
		engine: "whisper",
		repo: "openai/whisper-small",
		dtype: "q8",
		englishOnly: false,
		label: "Balanced (Whisper small)",
		description: "Whisper small, multilingual. More accurate than Fast, still light on CPU/RAM.",
		sizeHint: "~970 MB",
	},
	{
		key: "whisper-large-v3-turbo",
		engine: "whisper",
		repo: "openai/whisper-large-v3-turbo",
		dtype: "q4",
		englishOnly: false,
		label: "Turbo (Whisper large-v3)",
		description: "Whisper large-v3-turbo, 99 languages. Widest language coverage; large download, slower.",
		sizeHint: "~1.6 GB",
	},
	{
		key: "parakeet-tdt-0.6b-v3",
		engine: "transducer",
		mode: "offline",
		repo: "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
		files: {
			encoder: "encoder.int8.onnx",
			decoder: "decoder.int8.onnx",
			joiner: "joiner.int8.onnx",
			tokens: "tokens.txt",
		},
		englishOnly: false,
		label: "Parakeet TDT v3 (SoTA)",
		description: "NVIDIA Parakeet TDT 0.6B v3, 25 languages. Offline utterance recognition. Default.",
		sizeHint: "~680 MB",
	},
	{
		key: "nemotron-streaming-en-0.6b",
		engine: "transducer",
		mode: "online",
		repo: "csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
		files: {
			encoder: "encoder.int8.onnx",
			decoder: "decoder.int8.onnx",
			joiner: "joiner.int8.onnx",
			tokens: "tokens.txt",
		},
		englishOnly: true,
		label: "Nemotron 0.6B (live streaming, English)",
		description:
			"NVIDIA Nemotron Speech 0.6B, English only. Native streaming recognition with live words while you speak; 160 ms audio chunks.",
		sizeHint: "~630 MB",
	},
] as const satisfies readonly SttModelSpec[];

export const DEFAULT_STT_MODEL_KEY = "parakeet-tdt-0.6b-v3";

export type SttModelKey = (typeof STT_MODELS)[number]["key"];

/** A concrete entry from {@link STT_MODELS}; `key` is the literal tier union. */
export type SttModel = (typeof STT_MODELS)[number];

export const STT_MODEL_VALUES = [
	"whisper-base",
	"whisper-small",
	"whisper-large-v3-turbo",
	"parakeet-tdt-0.6b-v3",
	"nemotron-streaming-en-0.6b",
] as const satisfies readonly SttModelKey[];

type MissingSttModelValue = Exclude<SttModelKey, (typeof STT_MODEL_VALUES)[number]>;
type ExtraSttModelValue = Exclude<(typeof STT_MODEL_VALUES)[number], SttModelKey>;
const STT_MODEL_VALUES_MATCH_REGISTRY: MissingSttModelValue extends never
	? ExtraSttModelValue extends never
		? true
		: never
	: never = true;
void STT_MODEL_VALUES_MATCH_REGISTRY;

export const STT_MODEL_OPTIONS = STT_MODELS.map(({ key, label, description }) => ({
	value: key,
	label,
	description,
})) satisfies ReadonlyArray<{ value: SttModelKey; label: string; description: string }>;

export function isSttModelKey(value: string): value is SttModelKey {
	return STT_MODELS.some(model => model.key === value);
}

export function getSttModelSpec(key: string): SttModel | undefined {
	return STT_MODELS.find(model => model.key === key);
}

/** Resolve a catalog model id, falling back to the SoTA default when unknown. */
export function resolveSttModelSpec(key: string | undefined): SttModel {
	return (key !== undefined ? getSttModelSpec(key) : undefined) ?? getSttModelSpec(DEFAULT_STT_MODEL_KEY)!;
}
