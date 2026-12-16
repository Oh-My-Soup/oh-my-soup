import { describe, expect, it } from "bun:test";
import { istft, sineExcitation, stft } from "../src/tts/kokoro-istft";

describe("Kokoro harmonic source", () => {
	it("integrates pitch at frame centers and interpolates all nine harmonics at 24 kHz", () => {
		// A zero Box-Muller radius isolates the deterministic harmonic component.
		const waves = sineExcitation(Float32Array.of(100, 200, 300), () => 0);
		expect(waves).toHaveLength(900 * 9);
		const positions = [
			[0, 1.25],
			[149, 1.25],
			[225, 1.25 + (75.5 * 200) / 24_000],
			[300, 3.75 - (149.5 * 200) / 24_000],
			[450, 3.75 + (0.5 * 300) / 24_000],
			[899, 7.5],
		];
		for (const [sample, cycles] of positions) {
			for (let harmonic = 1; harmonic <= 9; harmonic++) {
				const expected = 0.1 * Math.sin(2 * Math.PI * cycles * harmonic);
				expect(waves[sample * 9 + harmonic - 1]).toBeCloseTo(expected, 6);
			}
		}
	});

	it("switches noise level above 10 Hz without resetting phase across unvoiced frames", () => {
		const waves = sineExcitation(Float32Array.of(10, 80), () => 1 / 8);
		// Uniform draws of 1/8 yield equal normal variates at angle pi/4.
		const gaussian = Math.sqrt(-Math.log(7 / 8));
		expect(waves[0]).toBeCloseTo((0.1 / 3) * gaussian, 7);
		expect(waves[300 * 9 - 1]).toBeCloseTo((0.1 / 3) * gaussian, 7);
		const cycles = (300 * 10 + 150.5 * 80) / 24_000;
		expect(waves[300 * 9]).toBeCloseTo(0.1 * Math.sin(2 * Math.PI * cycles) + 0.003 * gaussian, 7);
	});
});

describe("Kokoro 20-point STFT", () => {
	it("centers frames with reflection padding and keeps real-bin phase signs", () => {
		const samples = new Float32Array(40);
		samples[1] = 1;
		samples[39] = 0.5;
		const spectrum = stft(samples);
		expect(spectrum).toHaveLength(9 * 22);
		const window = (1 + Math.cos(Math.PI / 10)) / 2;
		// The first impulse and its reflection occupy taps 9 and 11.
		expect(spectrum[0]).toBeCloseTo(2 * window, 6);
		expect(spectrum[10]).toBeCloseTo(2 * window, 6);
		expect(spectrum[11 + 10]).toBeCloseTo(Math.PI, 6);
		// The final frame centers one sample beyond the clip, leaving tap 9.
		expect(spectrum[8 * 22 + 1]).toBeCloseTo(0.5 * window, 6);
		expect(spectrum[8 * 22 + 11 + 1]).toBeCloseTo((-9 * Math.PI) / 10, 6);
	});

	it("inverts DC and Nyquist without doubling either endpoint", () => {
		const spectrum = new Float32Array(9 * 22);
		for (let frame = 0; frame < 9; frame++) {
			spectrum[frame * 22] = 10;
			// Compensate for the odd hop so adjacent frames reinforce.
			spectrum[frame * 22 + 10] = 5;
			spectrum[frame * 22 + 21] = frame % 2 === 0 ? 0 : Math.PI;
		}
		const audio = istft(spectrum);
		expect(audio).toHaveLength(40);
		expect(audio[0]).toBeCloseTo((0.75 * 1.5) / 1.25, 6);
		expect(audio[20]).toBeCloseTo(1, 6);
		expect(audio[21]).toBeCloseTo(1 / 3, 6);
	});

	it("reconstructs nonperiodic audio including both edge hops", () => {
		const samples = Float32Array.from(
			{ length: 600 },
			(_, i) => 0.6 * Math.cos(i * 0.15) + 0.3 * Math.sin(i * i * 0.02),
		);
		const restored = istft(stft(samples));
		expect(restored).toHaveLength(samples.length);
		let maxError = 0;
		for (let i = 0; i < samples.length; i++) maxError = Math.max(maxError, Math.abs(restored[i] - samples[i]));
		expect(maxError).toBeLessThan(1e-6);
	});
});
