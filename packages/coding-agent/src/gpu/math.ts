import { type GpuJob, MAX_MACS, MAX_VALUES } from "./protocol";

const JOB_FIELDS: Record<keyof GpuJob, true> = {
	op: true,
	a: true,
	b: true,
	rows: true,
	inner: true,
	cols: true,
	expression: true,
	device: true,
};

function checkInput(values: Float32Array, name: string): void {
	if (!(values instanceof Float32Array) || !values.length || values.length > MAX_VALUES) {
		throw new Error(`${name} must be a Float32Array with 1 to ${MAX_VALUES} values`);
	}
}

export function assertFinite(values: Float32Array, name: string, nonzero = false): void {
	for (let i = 0; i < values.length; i++) {
		if (!Number.isFinite(values[i])) throw new Error(`${name} contains a non-finite float32 value`);
		if (nonzero && values[i] === 0) throw new Error("Division by zero");
	}
}

function dimension(value: number | undefined): value is number {
	return value !== undefined && Number.isInteger(value) && value > 0 && value <= MAX_VALUES;
}

function outputLength({ op, a, b, rows, inner, cols, expression }: GpuJob): number {
	if (op !== "matmul" && (rows !== undefined || inner !== undefined || cols !== undefined)) {
		throw new Error("Only matmul accepts rows, inner and cols");
	}
	if (op !== "kernel" && expression !== undefined) throw new Error("Only kernel accepts an expression");
	switch (op) {
		case "matmul":
			if (!dimension(rows) || !dimension(inner) || !dimension(cols)) {
				throw new Error("matmul requires positive integer rows, inner and cols within the input limit");
			}
			// Each factor is bounded before multiplication, including the validated A length for MACs.
			if (a.length !== rows * inner || b?.length !== inner * cols) throw new Error("Invalid matmul input shape");
			if (rows * cols > MAX_VALUES) throw new Error(`matmul output exceeds ${MAX_VALUES} values`);
			if (a.length * cols > MAX_MACS) throw new Error(`matmul exceeds ${MAX_MACS} multiply-accumulates`);
			return rows * cols;
		case "distance":
		case "cosine":
			if (!b || a.length % b.length !== 0) throw new Error(`${op} requires complete rows of width b.length`);
			return a.length / b.length;
		case "dot":
		case "add":
		case "sub":
		case "mul":
		case "div":
			if (b?.length !== a.length) throw new Error(`${op} requires a and b of equal length`);
			return op === "dot" ? 1 : a.length;
		case "sum":
		case "mean":
		case "min":
		case "max":
			if (b !== undefined) throw new Error(`${op} accepts only a`);
			return 1;
		case "kernel":
			if (typeof expression !== "string" || !/\S/.test(expression)) throw new Error("kernel requires an expression");
			if (b && b.length !== a.length) throw new Error("kernel requires b to match a.length when provided");
			return a.length;
		default:
			throw new Error("Unknown GPU operation");
	}
}

/** Check the worker boundary before allocating results or opening a device. */
export function validateJob(job: GpuJob): number {
	if (!job || typeof job !== "object") throw new Error("Invalid GPU job");
	const { device, op, a, b } = job;
	if (device !== undefined && device !== "auto" && device !== "cpu" && device !== "vulkan") {
		throw new Error("Expected device auto, cpu or vulkan");
	}
	checkInput(a, "a");
	for (const key in job) {
		if (!Object.hasOwn(JOB_FIELDS, key)) throw new Error("Unexpected GPU job field");
	}
	if (b !== undefined) checkInput(b, "b");
	const length = outputLength(job);
	assertFinite(a, "a");
	if (b) assertFinite(b, "b", op === "div");
	return length;
}

/** The engine already validated the job before choosing a backend. Standalone callers omit validatedLength. */
export function cpuMath(job: GpuJob, validatedLength = validateJob(job)): Float32Array {
	const { op, a } = job;
	if (op === "kernel") throw new Error("kernel requires a compiled expression");
	const b = job.b!;
	const out = new Float32Array(validatedLength);
	let sum = 0;
	switch (op) {
		case "add":
			for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
			break;
		case "sub":
			for (let i = 0; i < a.length; i++) out[i] = a[i] - b[i];
			break;
		case "mul":
			for (let i = 0; i < a.length; i++) out[i] = a[i] * b[i];
			break;
		case "div":
			for (let i = 0; i < a.length; i++) out[i] = a[i] / b[i];
			break;
		case "dot":
			for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
			out[0] = sum;
			break;
		case "sum":
		case "mean":
			for (let i = 0; i < a.length; i++) sum += a[i];
			out[0] = op === "sum" ? sum : sum / a.length;
			break;
		case "min":
		case "max": {
			const select = op === "min" ? Math.min : Math.max;
			let value = a[0];
			for (let i = 1; i < a.length; i++) value = select(value, a[i]);
			out[0] = value;
			break;
		}
		case "matmul": {
			const inner = job.inner!;
			const cols = job.cols!;
			let index = 0;
			for (let base = 0; base < a.length; base += inner) {
				for (let col = 0; col < cols; col++) {
					let dot = 0;
					for (let k = 0; k < inner; k++) dot += a[base + k] * b[k * cols + col];
					out[index++] = dot;
				}
			}
			break;
		}
		case "distance":
			for (let row = 0, base = 0; row < out.length; row++, base += b.length) {
				let squared = 0;
				for (let i = 0; i < b.length; i++) {
					const delta = a[base + i] - b[i];
					squared += delta * delta;
				}
				out[row] = Math.sqrt(squared);
			}
			break;
		case "cosine": {
			let bb = 0;
			for (let i = 0; i < b.length; i++) bb += b[i] * b[i];
			if (!bb) break;
			for (let row = 0, base = 0; row < out.length; row++, base += b.length) {
				let aa = 0;
				let ab = 0;
				for (let i = 0; i < b.length; i++) {
					const x = a[base + i];
					aa += x * x;
					ab += x * b[i];
				}
				if (aa) out[row] = ab / Math.sqrt(aa * bb);
			}
			break;
		}
	}
	assertFinite(out, "Output");
	return out;
}
