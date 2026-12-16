import type { Checkpoint } from "../inference/checkpoint";
import type { LinearEngine } from "../inference/linear";
import { attentionLayer, feedForward, layerNorm, whisperAttention, type WhisperConfig } from "./whisper-encoder";

export interface WhisperGeneration {
	decoder_start_token_id: number;
	eos_token_id: number;
	no_timestamps_token_id: number;
	lang_to_id: Record<string, number>;
	task_to_id: { transcribe: number };
	suppress_tokens: readonly number[];
	begin_suppress_tokens: readonly number[];
	max_length: number;
}

// Whisper uses a few names and codes that differ from current CLDR usage.
const aliases: Record<string, string> = {
	burmese: "my",
	castilian: "es",
	mandarin: "zh",
	valencian: "ca",
	farsi: "fa",
	haitian: "ht",
	letzeburgesch: "lb",
	pushto: "ps",
	panjabi: "pa",
	moldavian: "ro",
	moldovan: "ro",
	sinhalese: "si",
	flemish: "nl",
	filipino: "tl",
	tagalog: "tl",
	jv: "jw",
	javanese: "jw",
	myanmar: "my",
	cantonese: "yue",
	nynorsk: "nn",
};

export function whisperLanguage(ids: Record<string, number>, language?: string): number | undefined {
	const requested = language?.trim().toLowerCase();
	if (!requested || requested === "auto") return undefined;
	const code = requested.replace(/^<\||\|>$/g, "").split(/[-_]/, 1)[0]!;
	const id = ids[`<|${aliases[code] ?? code}|>`];
	if (id !== undefined) return id;
	const names = new Intl.DisplayNames("en", { type: "language" });
	for (const [token, candidate] of Object.entries(ids)) {
		if (names.of(token.slice(2, -2))?.toLowerCase() === requested) return candidate;
	}
	throw new Error(`Unsupported Whisper language: ${language}`);
}

// The multilingual vocabularies put all controls, including all 1501 timestamp
// tokens, after EOS. Restrict text decoding to the ordinary BPE ids and EOS.
export function whisperToken(logits: Float32Array, generation: WhisperGeneration, first: boolean): number {
	for (const id of generation.suppress_tokens) logits[id] = -Infinity;
	if (first) {
		for (const id of generation.begin_suppress_tokens) logits[id] = -Infinity;
	}
	let best = 0;
	for (let i = 1; i <= generation.eos_token_id; i++) {
		if (logits[i]! > logits[best]!) best = i;
	}
	return best;
}

function logProbability(logits: Float32Array, token: number, length: number): number {
	let high = -Infinity;
	for (let i = 0; i < length; i++) high = Math.max(high, logits[i]!);
	let sum = 0;
	for (let i = 0; i < length; i++) sum += Math.exp(logits[i]! - high);
	return logits[token]! - high - Math.log(sum);
}

export function openWhisperDecoder(
	weights: Checkpoint,
	engine: LinearEngine,
	config: WhisperConfig,
	generation: WhisperGeneration,
) {
	const { d_model: width, decoder_attention_heads: heads, max_source_positions: rows, vocab_size: vocab } = config;
	const capacity = Math.min(config.max_target_positions, generation.max_length);
	const languages = Object.values(generation.lang_to_id);
	const positions = weights.get("model.decoder.embed_positions.weight", [config.max_target_positions, width]);
	const embeddings = weights.get("model.decoder.embed_tokens.weight", [vocab, width]);
	// The output head is tied. Keep the original for lookups because the engine
	// takes ownership of its matrix and may pack or quantize it in place.
	const project = engine.linear(embeddings.slice(), width, vocab);
	const layers = Array.from({ length: config.decoder_layers }, (_, i) => {
		const prefix = `model.decoder.layers.${i}`;
		return {
			self: attentionLayer(weights, engine, `${prefix}.self_attn`, width),
			cross: attentionLayer(weights, engine, `${prefix}.encoder_attn`, width),
			ff: feedForward(weights, engine, prefix, width, config.decoder_ffn_dim),
			keys: new Float32Array(capacity * width),
			values: new Float32Array(capacity * width),
			audioKeys: new Float32Array(rows * width),
			audioValues: new Float32Array(rows * width),
		};
	});
	const normalize = layerNorm(weights, "model.decoder.layer_norm", width);
	const x = new Float32Array(width);
	const scratch = new Float32Array(width);
	const query = new Float32Array(width);
	const wide = new Float32Array(config.decoder_ffn_dim);
	const scores = new Float64Array(Math.max(rows, capacity));
	const logits = new Float32Array(vocab);

	function step(token: number, index: number, predict: boolean): void {
		const offset = index * width;
		for (let i = 0; i < width; i++) x[i] = embeddings[token * width + i]! + positions[offset + i]!;
		for (const { self, cross, ff, keys, values, audioKeys, audioValues } of layers) {
			self.normalize(x, scratch);
			self.key(scratch, keys.subarray(offset, offset + width));
			const current = self.value(scratch, values.subarray(offset, offset + width));
			if (index > 0) {
				self.query(scratch, query);
				whisperAttention(query, keys, values, width, heads, index + 1, scores);
			}
			self.project(x, index > 0 ? query : current, scratch);
			cross.normalize(x, scratch);
			cross.query(scratch, query);
			whisperAttention(query, audioKeys, audioValues, width, heads, rows, scores);
			cross.project(x, query, scratch);
			ff(x, scratch, wide);
		}
		if (predict) {
			normalize(x, scratch);
			project(scratch, logits);
		}
	}

	return (encoded: Float32Array, language?: number): number[] => {
		// The encoded window is constant for all decoder steps. Self-attention
		// starts again at row zero; no stale entries can enter the live prefix.
		for (const layer of layers) {
			layer.cross.key(encoded, layer.audioKeys);
			layer.cross.value(encoded, layer.audioValues);
		}
		step(generation.decoder_start_token_id, 0, true);
		if (language === undefined) {
			language = languages[0]!;
			for (const id of languages) if (logits[id]! > logits[language]!) language = id;
		}
		// <|nocaptions|> (renamed <|nospeech|> in v3) precedes <|notimestamps|>.
		const quiet = logProbability(logits, generation.no_timestamps_token_id - 1, vocab) > Math.log(0.6);
		step(language, 1, false);
		step(generation.task_to_id.transcribe, 2, false);
		let token = generation.no_timestamps_token_id;
		const tokens: number[] = [];
		let confidence = 0;
		for (let index = 3; index + 1 < capacity; index++) {
			step(token, index, true);
			token = whisperToken(logits, generation, index === 3);
			if (quiet) confidence += logProbability(logits, token, generation.eos_token_id + 1);
			if (token === generation.eos_token_id) break;
			tokens.push(token);
		}
		// A confident transcription wins over a high initial no-speech probability.
		return quiet && confidence / (tokens.length + 1) <= -1 ? [] : tokens;
	};
}
