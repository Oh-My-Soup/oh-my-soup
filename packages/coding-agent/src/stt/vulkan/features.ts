// Match sherpa-onnx v1.13.2's {offline,online}-recognizer-transducer-nemo-impl.h
// and kaldi-native-fbank v1.22.3, not the training-time torch.stft defaults.
const RATE = 16_000;
const HOP = 160;
const FRAME = 400;
const LEFT = (FRAME - HOP) / 2;
const FFT = 512;
const HALF = FFT / 2;
const BINS = 128;
const PREEMPHASIS = Math.fround(0.97);
const LOG_FLOOR = 2 ** -23; // std::numeric_limits<float>::epsilon(), before natural log

const reverse = new Uint8Array(HALF);
const cosine = new Float32Array(HALF);
const sine = new Float32Array(HALF);
for (let i = 0; i < HALF; i++) {
	reverse[i] = (reverse[i >>> 1]! >>> 1) | ((i & 1) << 7);
	const phase = (2 * Math.PI * i) / FFT;
	cosine[i] = Math.cos(phase);
	sine[i] = Math.sin(phase);
}

// snip_edges=false: centers are 80, 240, ...; repeat the endpoint when
// reflecting (-1 -> 0, end -> end-1), including on very short utterances.
function sample(wave: Float32Array, end: number, index: number): number {
	while (index < 0 || index >= end) index = index < 0 ? -index - 1 : 2 * end - index - 1;
	return wave[index]!;
}

// Pack even and odd samples as a single 256-point complex FFT. The input
// is already in bit-reversed order. Only positive, non-Nyquist bins have
// nonzero mel weights; overwrite real with their unscaled power spectrum.
function powerSpectrum(real: Float32Array, imag: Float32Array): void {
	for (let span = 2; span <= HALF; span *= 2) {
		const stride = FFT / span;
		for (let start = 0; start < HALF; start += span) {
			for (let i = start, k = 0; i < start + span / 2; i++, k += stride) {
				const j = i + span / 2;
				const c = cosine[k]!;
				const s = sine[k]!;
				const r = c * real[j]! + s * imag[j]!;
				const t = c * imag[j]! - s * real[j]!;
				real[j] = real[i]! - r;
				imag[j] = imag[i]! - t;
				real[i] = real[i]! + r;
				imag[i] = imag[i]! + t;
			}
		}
	}

	// Z[k] and conj(Z[256-k]) recover the even/odd transforms. The two
	// output powers are |even +/- exp(-2*pi*i*k/512)*odd|^2.
	for (let k = 1; k < HALF / 2; k++) {
		const j = HALF - k;
		const evenR = (real[k]! + real[j]!) * 0.5;
		const evenI = (imag[k]! - imag[j]!) * 0.5;
		const oddR = (imag[k]! + imag[j]!) * 0.5;
		const oddI = (real[j]! - real[k]!) * 0.5;
		const r = cosine[k]! * oddR + sine[k]! * oddI;
		const t = cosine[k]! * oddI - sine[k]! * oddR;
		real[k] = (evenR + r) ** 2 + (evenI + t) ** 2;
		real[j] = (evenR - r) ** 2 + (evenI - t) ** 2;
	}
	const mid = HALF / 2;
	real[mid] = real[mid]! ** 2 + imag[mid]! ** 2;
}

interface Filter {
	first: number;
	weights: Float32Array;
}

// KNF's librosa mode uses Slaney spacing (linear through 1 kHz, then
// logarithmic) and unit-area triangles in Hz, without rounding the edges.
export function melFilters(highHz: number, bins = BINS, fft = FFT): Filter[] {
	const logStep = Math.log(6.4) / 27;
	const step = (15 + Math.log(highHz / 1000) / logStep) / (bins + 1);
	const hzPerBin = RATE / fft;
	const edges = new Float32Array(bins + 2);
	for (let i = 0; i < edges.length; i++) {
		const mel = i * step;
		edges[i] = mel <= 15 ? (200 / 3) * mel : 1000 * Math.exp((mel - 15) * logStep);
	}
	const filters: Filter[] = [];
	for (let i = 0; i < bins; i++) {
		const left = edges[i]!;
		const center = edges[i + 1]!;
		const right = edges[i + 2]!;
		const first = Math.floor(left / hzPerBin) + 1;
		const weights = new Float32Array(Math.ceil(right / hzPerBin) - first);
		for (let k = 0; k < weights.length; k++) {
			const hz = (first + k) * hzPerBin;
			const weight = hz <= center ? (hz - left) / (center - left) : (right - hz) / (right - center);
			weights[k] = weight * (2 / (right - left));
		}
		filters.push({ first, weights });
	}
	return filters;
}

class FilterBank {
	readonly #filters: Filter[];
	readonly #window = new Float32Array(FRAME);
	// Synchronous scratch, fully overwritten per frame. No stream history here.
	readonly #real = new Float32Array(HALF);
	readonly #imag = new Float32Array(HALF);

	constructor(online: boolean) {
		// Only Nemotron overrides Sherpa's Povey window and -400 Hz high
		// cutoff (relative to Nyquist). Its Hann window is periodic.
		this.#filters = melFilters(online ? 8000 : 7600);
		const angle = (2 * Math.PI) / (online ? FRAME : FRAME - 1);
		for (let i = 0; i < FRAME; i++) {
			const hann = 0.5 - 0.5 * Math.cos(angle * i);
			this.#window[i] = online ? hann : hann ** 0.85;
		}
	}

	frame(wave: Float32Array, end: number, start: number, output: Float32Array, offset: number): void {
		const real = this.#real;
		const imag = this.#imag;
		// No dither or DC removal. Preemphasis restarts after reflection
		// in each frame; the first coefficient of either window is zero.
		let previous = 0;
		for (let i = 0; i < FRAME; i += 2) {
			const a = sample(wave, end, start + i);
			const b = sample(wave, end, start + i + 1);
			const j = reverse[i / 2]!;
			real[j] = (a - PREEMPHASIS * previous) * this.#window[i]!;
			imag[j] = (b - PREEMPHASIS * a) * this.#window[i + 1]!;
			previous = b;
		}
		for (let i = FRAME / 2; i < HALF; i++) {
			const j = reverse[i]!;
			real[j] = 0;
			imag[j] = 0;
		}
		powerSpectrum(real, imag);
		for (let i = 0; i < BINS; i++) {
			const { first, weights } = this.#filters[i]!;
			let energy = 0;
			for (let k = 0; k < weights.length; k++) energy += weights[k]! * real[first + k]!;
			output[offset + i] = Math.log(Math.max(energy, LOG_FLOOR));
		}
	}
}

const parakeet = new FilterBank(false);
const nemotron = new FilterBank(true);

// sherpa-onnx/csrc/math.cc: NemoNormalizePerFeature uses population
// variance and adds epsilon after the square root, not inside it.
function normalize(features: Float32Array, frames: number): void {
	for (let bin = 0; bin < BINS; bin++) {
		let sum = 0;
		let squares = 0;
		for (let i = bin; i < features.length; i += BINS) {
			const x = features[i]!;
			sum += x;
			squares += x * x;
		}
		const mean = sum / frames;
		const variance = Math.max(0, squares / frames - mean * mean);
		const scale = 1 / (Math.sqrt(variance) + 1e-5);
		for (let i = bin; i < features.length; i += BINS) features[i] = (features[i]! - mean) * scale;
	}
}

/** Complete 16 kHz mono utterance, frame-major [time, 128]. */
export function melFeatures(samples: Float32Array, online: boolean): Float32Array {
	const frames = Math.floor((samples.length + HOP / 2) / HOP);
	const output = new Float32Array(frames * BINS);
	const bank = online ? nemotron : parakeet;
	for (let i = 0; i < frames; i++) bank.frame(samples, samples.length, i * HOP - LEFT, output, i * BINS);
	if (!online && frames > 0) normalize(output, frames);
	return output;
}

const WINDOW = 25;
const STEP = 16;
const OVERLAP = WINDOW - STEP;

/** Nemotron's first window starts at mel frame zero, without dummy frames. */
export class OnlineFeatures {
	readonly #window = new Float32Array(WINDOW * BINS);
	readonly #buffer = new Float32Array(RATE);
	#samples = this.#buffer;
	#start = 0;
	#end = 0;
	#overlap = 0;
	#finished = false;

	push(samples: Float32Array): void {
		if (this.#finished) throw new Error("Cannot append audio after inputFinished");
		if (this.#end + samples.length > this.#samples.length) {
			const pending = this.#end - this.#start;
			const needed = pending + samples.length;
			if (needed > this.#samples.length) {
				// The worker can submit a whole recording before draining it.
				const grown = new Float32Array(Math.max(needed, this.#samples.length * 2));
				grown.set(this.#samples.subarray(this.#start, this.#end));
				this.#samples = grown;
			} else {
				this.#samples.copyWithin(0, this.#start, this.#end);
			}
			this.#start = 0;
			this.#end = pending;
		}
		this.#samples.set(samples, this.#end);
		this.#end += samples.length;
	}

	finish(): void {
		// Only flush the reflected right edge. The worker appends silence.
		this.#finished = true;
	}

	ready(): boolean {
		// Sherpa's IsReady uses processed + window_size < NumFramesReady:
		// the frame *after* the window must be available. KNF waits for its
		// right edge during capture, or just its midpoint after InputFinished.
		const lookahead = this.#start + WINDOW * HOP - LEFT;
		return this.#end >= lookahead + (this.#finished ? FRAME / 2 : FRAME);
	}

	/** Borrowed until the next call. Retain nine frames, compute only the new sixteen. */
	next(): Float32Array {
		if (!this.ready()) throw new RangeError("No complete Nemotron window");
		if (this.#overlap) this.#window.copyWithin(0, STEP * BINS);
		for (let i = this.#overlap; i < WINDOW; i++) {
			nemotron.frame(this.#samples, this.#end, this.#start + i * HOP - LEFT, this.#window, i * BINS);
		}
		this.#overlap = OVERLAP;
		this.#start += STEP * HOP;
		if (this.#samples !== this.#buffer && !this.ready()) {
			// Release a large backlog as soon as the caller has drained it.
			this.#buffer.set(this.#samples.subarray(this.#start, this.#end));
			this.#samples = this.#buffer;
			this.#end -= this.#start;
			this.#start = 0;
		}
		return this.#window;
	}

	/** Fresh input only. A Sherpa endpoint resets model state, not feature history. */
	reset(): void {
		this.#samples = this.#buffer;
		this.#start = 0;
		this.#end = 0;
		this.#overlap = 0;
		this.#finished = false;
	}
}
