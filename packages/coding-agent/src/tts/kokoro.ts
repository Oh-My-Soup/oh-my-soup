import { isRecord } from "@oh-my-soup/pi-utils";
import { loadCheckpoint, type ModelProgress, modelFile } from "../inference/checkpoint";
import { LinearEngine } from "../inference/linear";
import { openAcoustic } from "./kokoro-acoustic";
import { openVocoder } from "./kokoro-decoder";
import { KOKORO_SAMPLE_RATE, KOKORO_VOICES, KOKORO_WEIGHTS, kokoroVoiceFile } from "./models";
import { loadPhonemizer, type Phonemize } from "./runtime";

// PL-BERT has 512 positions, two of which are always the zero boundary tokens.
const MAX_PHONES = 510;
const STYLE_WIDTH = 256;

function currency(_match: string, symbol: string, amount: string, fraction?: string): string {
	const unit = symbol === "$" ? "dollar" : "pound";
	const whole = `${amount} ${unit}${amount === "1" ? "" : "s"}`;
	const cents = Number(fraction?.padEnd(2, "0") ?? 0);
	if (!cents) return whole;
	const change = symbol === "$" ? (cents === 1 ? "cent" : "cents") : cents === 1 ? "penny" : "pence";
	return `${whole} and ${cents} ${change}`;
}

/** Expand punctuation that is part of a word or number before separating prosody marks. */
function normalize(text: string): string {
	return text
		.normalize("NFKC")
		.replace(/[‘’]/g, "'")
		.replace(/[«»]/g, '"')
		.replace(/[[{]/g, "(")
		.replace(/[\]}]/g, ")")
		.replace(/、/g, ", ")
		.replace(/。/g, ". ")
		.replace(/\.{3,}/g, "…")
		.replace(/\bD[Rr]\.(?=\s+\p{Lu})/gu, "Doctor")
		.replace(/\bMr\./gi, "Mister")
		.replace(/\bMrs\./gi, "Mrs")
		.replace(/\bMs\./gi, "Miss")
		.replace(/\betc\.(?!\s+[A-Z])/gi, "etc")
		.replace(/\b(?:[a-z]\.){2,}/gi, word => word.slice(0, -1).replaceAll(".", " "))
		.replace(/(?<=\d),(?=\d{3}\b)/g, "")
		.replace(
			/(?<![$£.])\b(1[1-9]|20)(\d\d)(s?)\b(?!\.\d)/g,
			(year, century: string, rest: string, suffix: string) => {
				if (century === "20" && Number(rest) < 10) return year;
				const part = rest === "00" ? "hundred" : rest.startsWith("0") ? `oh ${rest[1]}` : rest;
				return `${century} ${part}${suffix}`;
			},
		)
		.replace(/([$£])(\d+)(?:\.(\d{1,2}))?\b/g, currency)
		.replace(/\b(\d{1,2}):([0-5]\d)\b/g, (_, hour: string, minutes: string) => {
			if (minutes === "00") return `${hour} o'clock`;
			return `${hour} ${minutes.startsWith("0") ? "oh " : ""}${Number(minutes)}`;
		})
		.replace(
			/(\d*)\.(\d+)/g,
			(_, whole: string, digits: string) => `${whole || "0"} point ${digits.split("").join(" ")}`,
		)
		.replace(/(?<=\d)[–-](?=\d)/g, " to ")
		.replace(/\s+/g, " ")
		.trim();
}

/** Convert untied eSpeak IPA to the single-character English phones used to train Kokoro v1. */
function kokoroPhones(ipa: string, british: boolean): string {
	let phones = ipa
		.replace(/\u0361|\u200d|\u0303/g, "")
		.replace(/ʔˌ?n\u0329/g, "tn")
		.replace(/(\S)\u0329/g, "ᵊ$1")
		.replaceAll("aɪ", "I")
		.replaceAll("aʊ", "W")
		.replaceAll("eɪ", "A")
		.replaceAll("ɔɪ", "Y")
		.replaceAll("dʒ", "ʤ")
		.replaceAll("tʃ", "ʧ")
		.replaceAll("əʊ", "Q")
		.replaceAll("oʊ", "O")
		.replaceAll("ʲ", "j")
		.replaceAll("ɚ", "əɹ")
		.replaceAll("r", "ɹ")
		.replace(/[xç]/g, "k")
		.replaceAll("ɐ", "ə")
		.replaceAll("ɬ", "l")
		.replaceAll("ɾ", "T")
		.replaceAll("ʔ", "t");
	if (british) {
		phones = phones.replaceAll("eə", "ɛː").replaceAll("iə", "ɪə");
	} else {
		phones = phones
			.replace(/ɜːɹ?/g, "ɜɹ")
			.replaceAll("ɪə", "iə")
			.replaceAll("ː", "");
	}
	return phones.replaceAll("o", "ɔ").replaceAll("e", "A");
}

async function phonemes(text: string, british: boolean, phonemize: Phonemize): Promise<string> {
	// eSpeak omits clause delimiters. Interleave the original punctuation and surrounding spaces.
	const parts = normalize(text).split(/( ?[;:,.!?—…"“”()]+ ?)/);
	for (let i = 0; i < parts.length; i += 2) {
		if (!parts[i]) continue;
		const ipa = await phonemize(parts[i], british ? "en" : "en-us");
		parts[i] = kokoroPhones(ipa.join(" "), british);
	}
	return parts.join("").trim();
}

/** Split on the last word boundary that fits. A single oversized word still makes forward progress. */
function* tokenChunks(phones: string, vocab: ReadonlyMap<string, number>): Generator<number[]> {
	let ids = [0];
	let space = 0;
	for (const phone of phones) {
		const id = vocab.get(phone);
		if (id === undefined) continue;
		if (ids.length === MAX_PHONES + 1) {
			const tail = space && phone !== " " ? ids.splice(space) : [];
			ids.push(0);
			yield ids;
			// The leading space in the carried word becomes the next start token.
			tail[0] = 0;
			ids = tail;
			space = 0;
		}
		if (phone === " ") {
			if (ids.length === 1 || ids.at(-1) === id) continue;
			space = ids.length;
		}
		ids.push(id);
	}
	if (ids.at(-1) === vocab.get(" ")) ids.pop();
	if (ids.length > 1) {
		ids.push(0);
		yield ids;
	}
}

async function loadVocabulary(repo: string, progress?: ModelProgress): Promise<Map<string, number>> {
	const config: unknown = await Bun.file(await modelFile(repo, "config.json", progress)).json();
	if (!isRecord(config) || !isRecord(config.vocab)) throw new Error(`Missing Kokoro vocabulary in ${repo}`);
	const vocab = new Map<string, number>();
	for (const [phone, id] of Object.entries(config.vocab)) {
		if (typeof id !== "number" || !Number.isInteger(id) || id <= 0 || id >= 178) {
			throw new Error(`Invalid Kokoro token for ${phone} in ${repo}`);
		}
		vocab.set(phone, id);
	}
	return vocab;
}

export interface KokoroTtsInstance {
	readonly device: string;
	generate(
		text: string,
		options: { voice: string; speed: number },
	): Promise<{ audio: Float32Array; sampling_rate: number }>;
	close(): void;
}

export async function openKokoro(
	repo: string,
	device: "auto" | "cpu" | "vulkan",
	dtype: string,
	progress?: ModelProgress,
): Promise<KokoroTtsInstance> {
	const phonemize = await loadPhonemizer(progress);
	const vocab = await loadVocabulary(repo, progress);
	const weights = await loadCheckpoint(repo, progress, KOKORO_WEIGHTS);
	const voices = new Map<string, Float32Array>();
	await Promise.all(
		KOKORO_VOICES.map(async ({ id }) => {
			const voice = await loadCheckpoint(repo, progress, kokoroVoiceFile(id));
			voices.set(id, voice.get("voice", [MAX_PHONES, 1, STYLE_WIDTH]));
		}),
	);
	const engine = new LinearEngine(device, dtype);
	try {
		const acoustic = openAcoustic(weights, engine);
		const vocoder = openVocoder(weights, engine);
		engine.prepare();
		return {
			device: engine.device,
			async generate(text: string, { voice, speed }: { voice: string; speed: number }) {
				const styles = voices.get(voice);
				if (!styles) throw new Error(`Unknown Kokoro voice: ${voice}`);
				const phones = await phonemes(text, voice.startsWith("b"), phonemize);
				const chunks: Float32Array[] = [];
				let length = 0;
				for (const ids of tokenChunks(phones, vocab)) {
					// Voice row zero corresponds to one phoneme; neither boundary counts.
					const offset = (ids.length - 3) * STYLE_WIDTH;
					const style = styles.subarray(offset, offset + STYLE_WIDTH);
					const { asr, f0, noise } = acoustic(ids, style, speed);
					const samples = vocoder(asr, f0, noise, style);
					chunks.push(samples);
					length += samples.length;
				}
				if (!length) throw new Error("Kokoro synthesis returned no audio samples");
				if (chunks.length === 1) return { audio: chunks[0], sampling_rate: KOKORO_SAMPLE_RATE };
				const audio = new Float32Array(length);
				let offset = 0;
				for (const samples of chunks) {
					audio.set(samples, offset);
					offset += samples.length;
				}
				return { audio, sampling_rate: KOKORO_SAMPLE_RATE };
			},
			close() {
				engine.close();
				voices.clear();
			},
		};
	} catch (error) {
		engine.close();
		throw error;
	}
}
