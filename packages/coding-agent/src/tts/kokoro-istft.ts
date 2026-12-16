const TAU = 2 * Math.PI;
const SAMPLE_RATE = 24_000;
const HOP = 5;
const SAMPLES_PER_PITCH = 10 * 6 * HOP;
const HARMONICS = 9;

/** Kokoro's fundamental and eight overtones, before the learned source mixer. */
export function sineExcitation(f0: Float32Array, random = Math.random): Float32Array {
	const frameSize = SAMPLES_PER_PITCH * HARMONICS;
	const waves = new Float32Array(f0.length * frameSize);
	const cycles = new Float64Array(HARMONICS);
	for (let frame = 0; frame < f0.length; frame++) {
		const voiced = f0[frame] > 10;
		const deviation = voiced ? 0.003 : 0.1 / 3;
		const start = frame * frameSize;
		// Independent Gaussian source noise, including in unvoiced regions.
		for (let i = start; i < start + frameSize; i += 2) {
			const radius = deviation * Math.sqrt(-2 * Math.log(1 - random()));
			const angle = TAU * random();
			waves[i] = radius * Math.cos(angle);
			waves[i + 1] = radius * Math.sin(angle);
		}

		// Nearest F0 expansion followed by linear downsampling samples the center
		// of each run (so the single initial phase perturbation is discarded).
		// Integrate there, then interpolate phase with half-pixel alignment.
		for (let h = 0; h < HARMONICS; h++) {
			const rate = (h + 1) / SAMPLE_RATE;
			const current = f0[frame] * rate;
			const step = current - Math.floor(current);
			cycles[h] = (cycles[h] + step * SAMPLES_PER_PITCH) % 1;
			if (!voiced) continue;
			const next = frame + 1 < f0.length ? f0[frame + 1] * rate : 0;
			const before = frame === 0 ? 0 : step;
			const after = next - Math.floor(next);
			for (let i = 0; i < SAMPLES_PER_PITCH; i++) {
				const offset = i + 0.5 - SAMPLES_PER_PITCH / 2;
				const phase = cycles[h] + offset * (offset < 0 ? before : after);
				waves[start + i * HARMONICS + h] += 0.1 * Math.sin(TAU * phase);
			}
		}
	}
	return waves;
}

// The generator uses a fixed 20-point real DFT with a periodic Hann window.
// Symmetric sample pairs share a cosine coefficient and opposite sine signs.
const HALF = 10;
const BINS = HALF + 1;
const WIDTH = BINS * 2;
const cosine = new Float64Array(HALF * BINS);
const sine = new Float64Array(HALF * BINS);
const windowSquared = new Float64Array(HALF);
for (let d = 0; d < HALF; d++) {
	const window = (1 + Math.cos((Math.PI * d) / HALF)) / 2;
	windowSquared[d] = window * window;
	for (let k = 0; k < BINS; k++) {
		const angle = (Math.PI * k * (HALF - d)) / HALF;
		cosine[d * BINS + k] = window * Math.cos(angle);
		// DC and Nyquist are real: the sign of even a tiny imaginary part
		// would flip the phase feature for negative coefficients.
		if (k !== HALF) sine[d * BINS + k] = window * Math.sin(angle);
	}
}

/** Centered, reflection-padded STFT. Each row holds 11 magnitudes then 11 angles. */
export function stft(samples: Float32Array): Float32Array {
	const frames = Math.floor(samples.length / HOP) + 1;
	const spectrum = new Float32Array(frames * WIDTH);
	const sum = new Float64Array(HALF);
	const difference = new Float64Array(HALF);
	const end = 2 * (samples.length - 1);
	for (let frame = 0; frame < frames; frame++) {
		const center = frame * HOP;
		const middle = samples[center < samples.length ? center : end - center];
		for (let d = 1; d < HALF; d++) {
			const left = samples[Math.abs(center - d)];
			const right = samples[center + d < samples.length ? center + d : end - center - d];
			sum[d] = left + right;
			difference[d] = left - right;
		}
		for (let k = 0; k < BINS; k++) {
			let real = middle * cosine[k];
			let imag = 0;
			for (let d = 1; d < HALF; d++) {
				real += cosine[d * BINS + k] * sum[d];
				imag -= sine[d * BINS + k] * difference[d];
			}
			spectrum[frame * WIDTH + k] = Math.sqrt(real * real + imag * imag);
			spectrum[frame * WIDTH + BINS + k] = Math.atan2(imag, real);
		}
	}
	return spectrum;
}

/** Invert the one-sided spectrum, overlap-add and remove the centering padding. */
export function istft(spectrum: Float32Array): Float32Array {
	const length = (spectrum.length / WIDTH - 1) * HOP;
	const audio = new Float32Array(length);
	const real = new Float64Array(BINS);
	const imag = new Float64Array(BINS);
	for (let frame = 0, center = 0; frame < spectrum.length; frame += WIDTH, center += HOP) {
		let middle = 0;
		for (let k = 0; k < BINS; k++) {
			const scale = k === 0 || k === HALF ? 1 : 2;
			const magnitude = spectrum[frame + k] * scale;
			const phase = spectrum[frame + BINS + k];
			real[k] = magnitude * Math.cos(phase);
			imag[k] = magnitude * Math.sin(phase);
			middle += real[k] * cosine[k];
		}
		if (center < length) audio[center] += middle;
		for (let d = 1; d < HALF; d++) {
			let even = 0;
			let odd = 0;
			for (let k = 0; k < BINS; k++) {
				even += real[k] * cosine[d * BINS + k];
				odd += imag[k] * sine[d * BINS + k];
			}
			if (center >= d) audio[center - d] += even - odd;
			if (center + d < length) audio[center + d] += even + odd;
		}
	}
	// Four overlapping Hann windows sum to 3/2 after squaring. Only the
	// outermost hop at either end lacks a contribution from outside the clip.
	for (let i = 0; i < length; i++) {
		const edge = Math.min(i, length - i);
		const norm = edge < HOP ? 1.5 - windowSquared[HOP + edge] : 1.5;
		audio[i] /= 2 * HALF * norm;
	}
	return audio;
}
