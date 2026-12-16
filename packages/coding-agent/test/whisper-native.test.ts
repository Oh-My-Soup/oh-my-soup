import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { getTinyModelsCacheDir, removeWithRetries } from "@oh-my-soup/pi-utils";
import { loadCheckpoint } from "../src/inference/checkpoint";
import { LinearEngine } from "../src/inference/linear";
import { appendWhisperTokens } from "../src/stt/whisper";
import { whisperFeatures } from "../src/stt/whisper-audio";
import { openWhisperDecoder, type WhisperGeneration, whisperLanguage, whisperToken } from "../src/stt/whisper-decoder";
import {
	openWhisperAttention,
	openWhisperEncoder,
	whisperAttention,
	type WhisperConfig,
} from "../src/stt/whisper-encoder";

const generation: WhisperGeneration = {
	decoder_start_token_id: 3,
	eos_token_id: 2,
	no_timestamps_token_id: 8,
	lang_to_id: { "<|en|>": 4, "<|fr|>": 5 },
	task_to_id: { transcribe: 6 },
	suppress_tokens: [7],
	begin_suppress_tokens: [2],
	max_length: 8,
};

const config: WhisperConfig = {
	d_model: 4,
	num_mel_bins: 2,
	max_source_positions: 2,
	max_target_positions: 8,
	encoder_layers: 1,
	decoder_layers: 1,
	encoder_attention_heads: 2,
	decoder_attention_heads: 2,
	encoder_ffn_dim: 16,
	decoder_ffn_dim: 16,
	vocab_size: 10,
};

// A complete, tiny F32 checkpoint. Uniform attention averages the visible
// values. Each MLP adds GELU(x) - GELU(-x) = x to the residual.
function miniatureWhisper(): Buffer {
	const header: Record<string, unknown> = {};
	const data: Buffer[] = [];
	let offset = 0;
	function tensor(name: string, ...shape: number[]) {
		const values = new Float32Array(shape.reduce((a, b) => a * b));
		header[`model.${name}`] = { dtype: "F32", shape, data_offsets: [offset, offset + values.byteLength] };
		data.push(Buffer.from(values.buffer));
		offset += values.byteLength;
		return values;
	}
	function norm(prefix: string) {
		tensor(`${prefix}.weight`, 4).fill(1);
		tensor(`${prefix}.bias`, 4);
	}
	for (const stack of ["encoder", "decoder"]) {
		norm(`${stack}.layer_norm`);
		const layer = `${stack}.layers.0`;
		const attention = stack === "encoder" ? ["self_attn"] : ["self_attn", "encoder_attn"];
		for (const block of attention) {
			const prefix = `${layer}.${block}`;
			norm(`${prefix}_layer_norm`);
			for (const proj of ["q", "k", "v", "out"]) {
				const w = tensor(`${prefix}.${proj}_proj.weight`, 4, 4);
				if (proj !== "k") tensor(`${prefix}.${proj}_proj.bias`, 4);
				if (proj === "v" || proj === "out") for (let i = 0; i < 4; i++) w[i * 5] = 1;
			}
		}
		norm(`${layer}.final_layer_norm`);
		const up = tensor(`${layer}.fc1.weight`, 16, 4);
		const down = tensor(`${layer}.fc2.weight`, 4, 16);
		tensor(`${layer}.fc1.bias`, 16);
		tensor(`${layer}.fc2.bias`, 4);
		for (let i = 0; i < 4; i++) {
			up[5 * i] = 1;
			up[5 * i + 16] = -1;
			down[17 * i] = 1;
			down[17 * i + 4] = -1;
		}
	}
	const conv1 = tensor("encoder.conv1.weight", 4, 2, 3);
	const conv2 = tensor("encoder.conv2.weight", 4, 4, 3);
	for (let i = 0; i < 2; i++) {
		conv1[i * 9 + 2] = 1;
		conv2[i * 15 + 1] = 1;
	}
	tensor("encoder.conv1.bias", 4);
	tensor("encoder.conv2.bias", 4);
	tensor("encoder.embed_positions.weight", 2, 4);
	const embeddings = tensor("decoder.embed_tokens.weight", 10, 4);
	for (const id of [0, 1, 2, 4, 5]) embeddings[id * 4 + (id % 4)] = 1;
	// End the sequence after exactly one text token.
	tensor("decoder.embed_positions.weight", 8, 4)[4 * 4 + 2] = 20;
	const json = Buffer.from(JSON.stringify(header));
	const size = Buffer.alloc(8);
	size.writeBigUInt64LE(BigInt(json.length));
	return Buffer.concat([size, json, ...data]);
}

describe("native Whisper", () => {
	for (const bins of [80, 128]) {
		it(`centers the 400-point Hann STFT, normalizes ${bins} Slaney bands and pads to 30 s`, () => {
			const features = whisperFeatures(bins);
			// Reflection preserves a 1 kHz cosine. With a periodic Hann its only
			// positive-frequency powers are 2500, 10000, 2500 at bins 24..26.
			const input = Float32Array.from({ length: 640 }, (_, i) => Math.cos((Math.PI * i) / 8));
			const output = features(input);
			expect(output.length).toBe(3000 * bins);
			const step = (15 + (27 * Math.log(8)) / Math.log(6.4)) / (bins + 1);
			const band = Math.round(15 / step) - 1;
			const [a, b, c] = [band, band + 1, band + 2].map(i => {
				const mel = i * step;
				return mel < 15 ? mel / 0.015 : 1000 * 6.4 ** ((mel - 15) / 27);
			});
			let energy = 0;
			for (const hz of [960, 1000, 1040]) {
				const triangle = Math.max(0, Math.min((hz - a!) / (b! - a!), (c! - hz) / (c! - b!)));
				energy += ((hz === 1000 ? 10000 : 2500) * triangle * 2) / (c! - a!);
			}
			const expected = 1 + Math.log10(energy) / 4;
			expect(output[band]).toBeCloseTo(expected, 5);
			expect(output[bins + band]).toBeCloseTo(expected, 5);
			expect(output.at(-1)).toBeCloseTo(Math.max(...output.subarray(0, 6 * bins)) - 2, 5);
			expect(features(new Float32Array()).every(x => x === -1.5)).toBe(true);
		});
	}

	it("uses separate softmaxes per head, a stable scale and only the initialized KV prefix", () => {
		const q = Float32Array.of(1, 0, 0, 1, 0, 1, 1, 0);
		const k = Float32Array.of(2001, 0, 0, 0, 2000, 0, 0, 1, NaN, NaN, NaN, NaN);
		const v = Float32Array.of(0, 1, 0, 1, 1, 0, 1, 0, NaN, NaN, NaN, NaN);
		whisperAttention(q, k, v, 4, 2, 2, new Float64Array(3));
		const p = 1 / (1 + Math.exp(1 / Math.sqrt(2)));
		const expected = [p, 1 - p, 1 - p, p, 0.5, 0.5, 0.5, 0.5];
		for (let i = 0; i < expected.length; i++) expect(q[i]).toBeCloseTo(expected[i]!, 6);
	});

	it("runs both stacks from safetensors and resets cross and causal state between languages", async () => {
		const cache = getTinyModelsCacheDir();
		await fs.mkdir(cache, { recursive: true });
		const dir = await fs.mkdtemp(path.join(cache, "whisper-test-"));
		const engine = new LinearEngine("cpu", "fp32");
		try {
			await Bun.write(path.join(dir, "model.safetensors"), miniatureWhisper());
			const weights = await loadCheckpoint(path.basename(dir));
			const encode = openWhisperEncoder(weights, engine, config);
			const decode = openWhisperDecoder(weights, engine, config, generation);
			engine.prepare();
			const encoded = encode(Float32Array.of(0, 0, 1, 0, 0, 0, 0, 1));
			// Center taps after stride 2 preserve the two different channels.
			// The uniform attention update is the mean of their normalized rows.
			function normalized(x: number[]) {
				const mean = x.reduce((a, b) => a + b) / x.length;
				const variance = x.reduce((s, v) => s + (v - mean) ** 2, 0) / x.length;
				return x.map(v => (v - mean) / Math.sqrt(variance + 1e-5));
			}
			// GELU(GELU(1)), evaluated via the normal CDF power series.
			let g = 1;
			for (let n = 0; n < 2; n++) {
				let term = g;
				let integral = g;
				for (let j = 1; j < 12; j++) {
					term *= (-g * g) / (2 * j);
					integral += term / (2 * j + 1);
				}
				g *= 0.5 + integral / Math.sqrt(2 * Math.PI);
			}
			const first = normalized([g, 0, 0, 0]);
			const second = normalized([0, g, 0, 0]);
			const residual = first.map((v, i) => (v + second[i]!) / 2 + (i === 0 ? g : 0));
			const expected = normalized(normalized(residual).map((v, i) => v + residual[i]!));
			for (let i = 0; i < 4; i++) {
				expect(encoded[i]).toBeCloseTo(expected[i]!, 5);
				expect(encoded[i + 4]).toBeCloseTo(expected[i < 2 ? 1 - i : i]!, 5);
			}
			const english = Float32Array.of(0.1, 0, 0, 0, 0.1, 0, 0, 0);
			const french = Float32Array.of(0, 0.1, 0, 0, 0, 0.1, 0, 0);
			expect(decode(english)).toEqual([0]);
			expect(decode(french)).toEqual([1]);
			expect(decode(english, 5)).toEqual([1]);
			expect(decode(french, 4)).toEqual([0]);
		} finally {
			engine.close();
			await removeWithRetries(dir);
		}
	});

	it("honors source codes, names and aliases, and excludes controls and timestamps from text", () => {
		const ids = { ...generation.lang_to_id, "<|jw|>": 23 };
		expect(whisperLanguage(ids, "auto")).toBeUndefined();
		expect(whisperLanguage(ids, "fr-CA")).toBe(5);
		expect(whisperLanguage(ids, "English")).toBe(4);
		expect(whisperLanguage(ids, "<|fr|>")).toBe(5);
		expect(whisperLanguage(ids, "jv")).toBe(23);
		expect(() => whisperLanguage(ids, "unknown")).toThrow(/Unsupported Whisper language/);
		const logits = Float32Array.of(8, 5, 9, 10, 20, 30, 40, 50, 60, 100);
		const options = { ...generation, suppress_tokens: [0] };
		expect(whisperToken(logits.slice(), options, true)).toBe(1);
		expect(whisperToken(logits, options, false)).toBe(2);
	});

	it("stitches overlapping token windows despite a boundary disagreement without deleting earlier repeats", () => {
		const tokens = [10, 11, 12, 13, 10, 11, 12, 13];
		appendWhisperTokens(tokens, [10, 11, 12, 14, 15], 4);
		expect(tokens).toEqual([10, 11, 12, 13, 10, 11, 12, 14, 15]);
		appendWhisperTokens(tokens, [14, 15, 16], 0);
		expect(tokens.slice(-5)).toEqual([14, 15, 14, 15, 16]);
	});

	it.skipIf(process.env.PI_STT_DEVICE !== "vulkan")("matches CPU attention across a partial Vulkan group", () => {
		const rows = 131;
		const width = 128;
		const n = rows * width;
		const gpu = openWhisperAttention({ ...config, d_model: width, max_source_positions: rows });
		try {
			const qkv = Float32Array.from({ length: 3 * n }, (_, i) => Math.sin(i * 0.13) + Math.cos(i * 0.03));
			gpu.io.set(qkv);
			gpu.run(dispatch => {
				dispatch("whisperKV", Math.ceil(n / 128), 1, 1, rows, width);
				dispatch("whisperAttention", rows, 2, 1, rows, width);
			});
			const q = qkv.subarray(0, n);
			whisperAttention(q, qkv.subarray(n, 2 * n), qkv.subarray(2 * n), width, 2, rows, new Float64Array(rows));
			let error = 0;
			for (let i = 0; i < n; i++) error = Math.max(error, Math.abs(gpu.io[i]! - q[i]!));
			expect(error).toBeLessThan(1e-5);
		} finally {
			gpu.close();
		}
	});
});
