import { melFilters } from "./vulkan/features";

export const WHISPER_SAMPLES = 30 * 16_000;
const HOP = 160;
const FFT = 400;
const FRAMES = WHISPER_SAMPLES / HOP;

// Whisper's 400-point STFT cannot be zero-extended to the 512-point NeMo
// transform: the mel triangles are sampled at exactly 40 Hz intervals.
const radices = [2, 2, 2, 2, 5, 5];
const order = new Uint16Array(FFT);
const cosine = new Float64Array(FFT);
const sine = new Float64Array(FFT);
const hann = new Float64Array(FFT);
for (let i = 0; i < FFT; i++) {
	const phase = (2 * Math.PI * i) / FFT;
	cosine[i] = Math.cos(phase);
	sine[i] = -Math.sin(phase);
	hann[i] = (1 - cosine[i]!) * 0.5;
	let digits = i;
	let reversed = 0;
	for (const radix of radices) {
		reversed = reversed * radix + (digits % radix);
		digits = Math.floor(digits / radix);
	}
	order[i] = reversed;
}

// In-place mixed-radix Cooley-Tukey. One butterfly reads up to five
// subtransforms; combine them before overwriting any of their bins.
function spectrum(real: Float64Array, imag: Float64Array, r: Float64Array, im: Float64Array): void {
	let width = 1;
	for (const radix of radices) {
		const span = width * radix;
		const step = FFT / span;
		for (let start = 0; start < FFT; start += span) {
			for (let k = 0; k < width; k++) {
				const base = start + k;
				for (let b = 0; b < radix; b++) {
					let x = real[base]!;
					let y = imag[base]!;
					const stride = (k + b * width) * step;
					for (let j = 1; j < radix; j++) {
						const index = base + j * width;
						const w = (j * stride) % FFT;
						x += real[index]! * cosine[w]! - imag[index]! * sine[w]!;
						y += real[index]! * sine[w]! + imag[index]! * cosine[w]!;
					}
					r[b] = x;
					im[b] = y;
				}
				for (let b = 0; b < radix; b++) {
					real[base + b * width] = r[b]!;
					imag[base + b * width] = im[b]!;
				}
			}
		}
		width = span;
	}
	for (let i = 1; i < FFT / 2; i++) real[i] = real[i]! ** 2 + imag[i]! ** 2;
}

/** Returns a borrowed, time-major [3000, bins] log-mel window of 16 kHz mono audio. */
export function whisperFeatures(bins: number): (samples: Float32Array) => Float32Array {
	const filters = melFilters(8000, bins, FFT);
	const real = new Float64Array(FFT);
	const imag = new Float64Array(FFT);
	const r = new Float64Array(5);
	const im = new Float64Array(5);
	const output = new Float32Array(FRAMES * bins);
	return samples => {
		let peak = -10;
		let offset = 0;
		// Pad to 30 s before reflect-padding the STFT, excluding the endpoints.
		// Drop the final frame at t=30 s. Skip FFTs entirely in the silent tail.
		for (let frame = 0; frame < FRAMES; frame++) {
			const start = frame * HOP - FFT / 2;
			if (start >= samples.length) break;
			for (let i = 0; i < FFT; i++) {
				const tap = order[i]!;
				const t = Math.abs(start + tap);
				const index = t < WHISPER_SAMPLES ? t : 2 * WHISPER_SAMPLES - 2 - t;
				real[i] = (samples[index] ?? 0) * hann[tap]!;
			}
			imag.fill(0);
			spectrum(real, imag, r, im);
			for (let i = 0; i < bins; i++) {
				const { first, weights } = filters[i]!;
				let energy = 0;
				for (let j = 0; j < weights.length; j++) energy += real[first + j]! * weights[j]!;
				const log = Math.log10(Math.max(energy, 1e-10));
				peak = Math.max(peak, log);
				output[offset++] = log;
			}
		}
		const floor = Math.max(-10, peak - 8);
		for (let i = 0; i < offset; i++) output[i] = (Math.max(output[i]!, floor) + 4) / 4;
		output.fill((floor + 4) / 4, offset);
		return output;
	};
}
