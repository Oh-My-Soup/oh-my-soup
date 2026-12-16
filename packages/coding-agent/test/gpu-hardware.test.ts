import { expect, it } from "bun:test";
import { compileExpression } from "../src/gpu/expression";
import { cpuMath } from "../src/gpu/math";
import { type GpuJob, MAX_MACS, MAX_VALUES } from "../src/gpu/protocol";
import { ComputeDevice } from "../src/gpu/vulkan";

function parity(gpu: ComputeDevice, job: GpuJob): Float32Array {
	const expression = job.op === "kernel" ? compileExpression(job.expression!) : undefined;
	const expected = expression ? expression.run(job.a, job.b) : cpuMath(job);
	const actual = gpu.run(job, expression?.slang);
	expect(actual.length).toBe(expected.length);
	for (let i = 0; i < actual.length; i++) {
		const tolerance = 1e-5 * Math.max(1, Math.abs(expected[i]));
		if (!(Math.abs(actual[i] - expected[i]) <= tolerance)) {
			throw new Error(`${job.op}[${i}]: expected ${expected[i]}, got ${actual[i]}`);
		}
	}
	return actual;
}

// PI_GPU_DEVICE=vulkan requires a real Vulkan device and Slang SDK. No auto fallback or model weights.
it.skipIf(process.env.PI_GPU_DEVICE !== "vulkan")(
	"matches CPU math across reused Vulkan buffers, partial tiles and split reductions",
	() => {
		const gpu = new ComputeDevice();
		try {
			const a = Float32Array.from({ length: 2053 }, (_, i) => (i % 17) - 8);
			const b = Float32Array.from(a, (_, i) => (i % 7) + 1);
			for (const op of ["add", "sub", "mul", "div", "dot"] as const) parity(gpu, { op, a, b });
			parity(gpu, { op: "mean", a });
			parity(gpu, { op: "min", a: b });
			parity(gpu, { op: "max", a: b.map(x => -x) });
			const full = new Float32Array(MAX_VALUES).fill(1);
			full[MAX_VALUES - 1] = -1;
			parity(gpu, { op: "sum", a: full });
			parity(gpu, { op: "distance", a: full, b: Float32Array.of(-1) });
			const vectors = new Float32Array(3 * a.length);
			vectors.set(a);
			vectors.set(b, 2 * a.length);
			for (const op of ["cosine", "distance"] as const) parity(gpu, { op, a: vectors, b });
			parity(gpu, { op: "cosine", a, b: new Float32Array(a.length) });
			parity(gpu, { op: "cosine", a: a.subarray(0, 51), b: b.subarray(0, 17) });
			// Squaring these directly in f32 would overflow or underflow before normalization.
			for (const [x, y] of [
				[1e25, 1],
				[1e-25, 1e-25],
			]) {
				parity(gpu, { op: "cosine", a: Float32Array.of(x), b: Float32Array.of(y) });
			}
			const tiny = Float32Array.of(1e-25);
			const distance = gpu.run({ op: "distance", a: tiny, b: Float32Array.of(0) });
			expect(distance[0] / tiny[0]).toBeCloseTo(1, 5);
			const mixed = new Float32Array(2053);
			mixed[1] = 1e-25;
			mixed[130] = 1e25;
			mixed[2048] = -2e25;
			parity(gpu, { op: "cosine", a: mixed, b });
			parity(gpu, { op: "distance", a: mixed, b });

			for (const [rows, inner, cols] of [
				[3, 2, 5],
				[11, 35, 19],
				[3, 4097, 2],
			]) {
				const left = Float32Array.from({ length: rows * inner }, (_, i) => (i % 13) - 6);
				const right = Float32Array.from({ length: inner * cols }, (_, i) => (i % 5) - 2);
				parity(gpu, { op: "matmul", a: left, b: right, rows, inner, cols });
			}
			// Exercise both output and MAC limits without doing a second 268M-operation product on the CPU.
			const side = Math.sqrt(MAX_VALUES);
			const inner = MAX_MACS / MAX_VALUES;
			// Keep every partial integer sum below 2^24 so the equality check is exact in f32.
			const left = Float32Array.from({ length: side * inner }, (_, i) => Math.floor(i / inner) % 251);
			const right = Float32Array.from({ length: side * inner }, (_, i) => (i % side) % 241);
			const product = gpu.run({ op: "matmul", a: left, b: right, rows: side, inner, cols: side });
			expect(product.length).toBe(MAX_VALUES);
			for (let i = 0; i < product.length; i++) {
				const expected = (Math.floor(i / side) % 251) * ((i % side) % 241) * inner;
				if (product[i] !== expected) throw new Error(`matmul[${i}]: expected ${expected}, got ${product[i]}`);
			}
		} finally {
			gpu.close();
		}
	},
	60_000,
);

it.skipIf(process.env.PI_GPU_DEVICE !== "vulkan")(
	"reuses a compiled expression with new inputs, no stale y, and independent results after eviction",
	() => {
		const gpu = new ComputeDevice();
		try {
			const expression = "(x < 0 ? -x : sqrt(x)) + y + i / n";
			const a = Float32Array.from({ length: 131 }, (_, i) => i - 65);
			const b = new Float32Array(a.length).fill(3);
			const first = parity(gpu, { op: "kernel", a, b, expression });
			parity(gpu, { op: "kernel", a: Float32Array.of(4, -1, 0), expression });
			// Cycle past the bounded cache, then request the original pipeline again.
			for (let i = 1; i <= 16; i++) parity(gpu, { op: "kernel", a, expression: `x * ${i} + 1` });
			parity(gpu, { op: "kernel", a: b, b: a, expression });
			expect(first[0]).toBe(68);
		} finally {
			gpu.close();
		}
	},
	60_000,
);
