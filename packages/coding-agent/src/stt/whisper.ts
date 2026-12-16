import { Tokenizer } from "@huggingface/tokenizers";
import { loadCheckpoint, modelFile, type ModelProgress } from "../inference/checkpoint";
import { LinearEngine } from "../inference/linear";
import type { SpeechGpu } from "./vulkan/gpu";
import { WHISPER_SAMPLES, whisperFeatures } from "./whisper-audio";
import { openWhisperDecoder, type WhisperGeneration, whisperLanguage } from "./whisper-decoder";
import { openWhisperAttention, openWhisperEncoder, type WhisperConfig } from "./whisper-encoder";

export interface WhisperRecognizer {
	readonly device: string;
	transcribe(samples: Float32Array, language?: string): Promise<string>;
	close(): void;
}

// Match a suffix of the preceding window against a prefix of this one. Allow
// local disagreements near the edges; splice in the middle of the aligned
// region where both windows have context. Work only on the adjacent windows,
// not the entire recording. Decode BPE bytes after joining, including for CJK.
export function appendWhisperTokens(tokens: number[], next: number[], previousLength: number): void {
	let overlap = 0;
	let best = 0;
	const limit = Math.min(tokens.length, previousLength, next.length);
	for (let length = 1; length <= limit; length++) {
		let matches = 0;
		for (let i = 0; i < length; i++) {
			if (tokens[tokens.length - length + i] === next[i]) matches++;
		}
		if (matches > best && matches * 2 > length) {
			best = matches;
			overlap = length;
		}
	}
	const cut = Math.floor(overlap / 2);
	tokens.length -= overlap - cut;
	for (let i = cut; i < next.length; i++) tokens.push(next[i]!);
}

interface WhisperModel {
	device: string;
	resources: DisposableStack;
	transcribe(samples: Float32Array, language?: string): string;
}

async function prepareWhisper(
	repo: string,
	device: "auto" | "cpu" | "vulkan",
	dtype: string,
	progress?: ModelProgress,
): Promise<WhisperModel> {
	const json = async (name: string) => Bun.file(await modelFile(repo, name, progress)).json();
	const [config, generation, tokenizerJson, tokenizerConfig]: [WhisperConfig, WhisperGeneration, object, object] =
		await Promise.all([
			json("config.json"),
			json("generation_config.json"),
			json("tokenizer.json"),
			json("tokenizer_config.json"),
		]);
	// The batched attention shader has 64-wide heads and 1500 score slots;
	// the convolutional stem consumes the corresponding 3000 log-mel frames.
	if (
		config.max_source_positions !== 1500 ||
		config.d_model !== config.encoder_attention_heads * 64 ||
		config.d_model !== config.decoder_attention_heads * 64 ||
		config.encoder_ffn_dim !== 4 * config.d_model ||
		(config.num_mel_bins !== 80 && config.num_mel_bins !== 128)
	) {
		throw new Error(`Unsupported Whisper dimensions for ${repo}`);
	}
	const tokenizer = new Tokenizer(tokenizerJson, tokenizerConfig);
	const weights = await loadCheckpoint(repo, progress);
	using startup = new DisposableStack();
	let gpu: SpeechGpu | undefined;
	if (device !== "cpu") {
		try {
			gpu = openWhisperAttention(config);
		} catch (error) {
			if (device === "vulkan") throw error;
		}
	}
	if (gpu) startup.defer(() => gpu?.close());
	const engine = startup.adopt(new LinearEngine(gpu ? device : "cpu", dtype), value => value.close());
	const features = whisperFeatures(config.num_mel_bins);
	const encode = openWhisperEncoder(weights, engine, config);
	const decode = openWhisperDecoder(weights, engine, config, generation);
	engine.prepare();
	if (engine.device === "cpu" && gpu) {
		gpu.close();
		gpu = undefined;
	}
	return {
		device: engine.device,
		resources: startup.move(),
		transcribe(samples: Float32Array, language?: string) {
			const source = whisperLanguage(generation.lang_to_id, language);
			const tokens: number[] = [];
			let previousLength = 0;
			// The former pipeline's stride was five seconds on each side.
			const step = WHISPER_SAMPLES - 2 * 5 * 16_000;
			for (let start = 0; start < samples.length; start += step) {
				const window = samples.subarray(start, start + WHISPER_SAMPLES);
				if (window.some(Boolean)) {
					const next = decode(encode(features(window), gpu), source);
					appendWhisperTokens(tokens, next, previousLength);
					previousLength = next.length;
				} else {
					previousLength = 0;
				}
				if (start + WHISPER_SAMPLES >= samples.length) break;
			}
			return tokens.length ? tokenizer.decode(tokens, { skip_special_tokens: true }).trim() : "";
		},
	};
}

export async function openWhisper(
	repo: string,
	device: "auto" | "cpu" | "vulkan",
	dtype: string,
	progress?: ModelProgress,
): Promise<WhisperRecognizer> {
	let model: WhisperModel | undefined = await prepareWhisper(repo, device, dtype, progress);
	return {
		device: model.device,
		async transcribe(samples, language) {
			if (!model) throw new Error("Whisper recognizer closed");
			return model.transcribe(samples, language);
		},
		close() {
			model?.resources.dispose();
			model = undefined;
		},
	};
}
