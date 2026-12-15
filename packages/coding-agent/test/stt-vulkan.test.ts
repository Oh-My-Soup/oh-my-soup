import { expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { SttClient } from "../src/stt/asr-client";
import { isSttModelCached } from "../src/stt/downloader";

// Requires Vulkan, Slang and cached Nemotron streaming weights. Set PI_STT_DEVICE=vulkan
// and point OMS_TEST_NEMOTRON_WAV at the model repo's original test_wavs/0.wav (16 kHz mono PCM16).
const wavPath = process.env.OMS_TEST_NEMOTRON_WAV;

it.skipIf(process.env.PI_STT_DEVICE !== "vulkan" || !wavPath)(
	"preserves Nemotron decoder tokens across Vulkan streaming chunks",
	async () => {
		const model = "nemotron-streaming-en-0.6b";
		expect(await isSttModelCached(model)).toBe(true);

		const wav = await fs.readFile(wavPath!);
		const data = wav.indexOf("data", 36);
		expect(data).toBeGreaterThanOrEqual(36);
		const pcm = new Int16Array(wav.buffer, wav.byteOffset + data + 8, wav.readUInt32LE(data + 4) / 2);

		const client = new SttClient();
		try {
			const stream = client.startStream(model);
			let transcript: string;
			try {
				const sizes = [317, 1024, 509, 761];
				for (let offset = 0, i = 0; offset < pcm.length; i++) {
					const chunk = pcm.subarray(offset, offset + sizes[i % sizes.length]!);
					stream.pushAudio(Float32Array.from(chunk, sample => sample / 32768));
					offset += chunk.length;
				}
			} finally {
				transcript = await stream.stop();
			}
			// Replaying the previous chunk's last LSTM token lost syllables in both phrases.
			expect(transcript).toMatch(/early nightfall/i);
			expect(transcript).toMatch(/quarter of/i);
		} finally {
			await client.terminate();
		}
	},
	120_000,
);
