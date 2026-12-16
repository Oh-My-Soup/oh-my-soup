import { describe, expect, it } from "bun:test";
import { GpuEngine } from "../src/gpu/engine";
import { compileExpression } from "../src/gpu/expression";
import { cpuMath, validateJob } from "../src/gpu/math";
import { type GpuJob, MAX_VALUES } from "../src/gpu/protocol";

describe("GPU numeric operations", () => {
	it("keeps element order, rounds to f32 and returns scalar reductions in a single lane", () => {
		const a = Float32Array.of(6, -4, 1);
		const b = Float32Array.of(2, 2, -3);
		expect(cpuMath({ op: "add", a, b })).toEqual(Float32Array.of(8, -2, -2));
		expect(cpuMath({ op: "sub", a, b })).toEqual(Float32Array.of(4, -6, 4));
		expect(cpuMath({ op: "mul", a, b })).toEqual(Float32Array.of(12, -8, -3));
		expect(cpuMath({ op: "div", a, b })).toEqual(Float32Array.of(3, -2, -1 / 3));
		expect(cpuMath({ op: "dot", a, b })).toEqual(Float32Array.of(1));
		expect(cpuMath({ op: "sum", a })).toEqual(Float32Array.of(3));
		expect(cpuMath({ op: "mean", a })).toEqual(Float32Array.of(1));
		expect(cpuMath({ op: "min", a })).toEqual(Float32Array.of(-4));
		expect(cpuMath({ op: "max", a })).toEqual(Float32Array.of(6));
	});

	it("multiplies rectangular row-major views without reading outside either view", () => {
		const a = Float32Array.of(NaN, 1, 2, 3, -2, 4, 1, NaN).subarray(1, 7);
		const b = Float32Array.of(1, 2, 0, -1, 0, 1, -2, 3, -1, 1, 2, 1, NaN).subarray(0, 12);
		const output = cpuMath({ op: "matmul", a, b, rows: 2, inner: 3, cols: 4 });
		expect(output).toEqual(Float32Array.of(-2, 7, 2, 8, -3, 1, -6, 15));
	});

	it("compares each row to one query and handles either zero norm", () => {
		const a = Float32Array.of(0, 0, 3, 4, -3, -4, 4, -3, 3, 0);
		const b = Float32Array.of(3, 4);
		expect(cpuMath({ op: "cosine", a, b })).toEqual(Float32Array.of(0, 1, -1, 0, 0.6));
		expect(cpuMath({ op: "cosine", a, b: new Float32Array(2) })).toEqual(new Float32Array(5));
		expect(cpuMath({ op: "distance", a, b })).toEqual(Float32Array.of(5, 0, 10, Math.sqrt(50), 4));
	});

	it("bounds output and work independently even when both input buffers fit", () => {
		const square = new Float32Array(1024 * 256);
		const limit: GpuJob = { op: "matmul", rows: 1024, inner: 256, cols: 1024, a: square, b: square };
		expect(validateJob(limit)).toBe(MAX_VALUES);
		const over = new Float32Array(1024 * 257);
		expect(() => validateJob({ ...limit, inner: 257, a: over, b: over })).toThrow(/multiply/i);
		const a = new Float32Array(1025);
		expect(() => validateJob({ ...limit, rows: 1025, inner: 1, a, b: a.subarray(1) })).toThrow(/output/i);
	});
});

describe("GPU engine", () => {
	it("rejects invalid IPC inputs and unsafe source before opening Vulkan", () => {
		let opens = 0;
		const engine = new GpuEngine(() => {
			opens++;
			throw new Error("Unexpected device initialization");
		});
		const a = Float32Array.of(2);
		const b = Float32Array.of(1, 3);
		const invalid: unknown[] = [
			{ op: "unknown", a },
			{ op: "sum", a, device: "cuda" },
			{ op: "sum", a, shader: "x" },
			{ op: "sum", a: [1] },
			{ op: "sum", a: new Float32Array() },
			{ op: "sum", a: new Float32Array(MAX_VALUES + 1) },
			{ op: "sum", a: Float32Array.of(NaN) },
			{ op: "mul", a, b: Float32Array.of(Infinity) },
			{ op: "add", a },
			{ op: "dot", a, b },
			{ op: "div", a, b: Float32Array.of(-0) },
			{ op: "mean", a, b },
			{ op: "cosine", a, b },
			{ op: "distance", a, b: new Float32Array() },
			{ op: "sub", a, b: a, rows: 1 },
			{ op: "max", a, expression: "x" },
			{ op: "matmul", a, b, rows: 1, cols: 2 },
			{ op: "matmul", a, b, rows: 1, inner: 1, cols: 1 },
			{ op: "matmul", a, b: new Float32Array(4), rows: 0.5, inner: 2, cols: 2 },
			{ op: "matmul", a, b, rows: 2 ** 32 + 1, inner: 1, cols: 2 },
			{ op: "kernel", a },
			{ op: "kernel", a, b, expression: "x + y" },
			{ op: "kernel", a, expression: "x; outputValues[0] = y" },
		];
		for (const job of invalid) expect(() => engine.compute(job as GpuJob)).toThrow();
		expect(opens).toBe(0);
	});

	it("stays cold on forced CPU and rejects non-finite results after f32 conversion", () => {
		let opens = 0;
		const engine = new GpuEngine(() => {
			opens++;
			throw new Error("Unexpected device initialization");
		});
		const a = Float32Array.of(3e38);
		const b = Float32Array.of(2);
		expect(engine.compute({ device: "cpu", op: "kernel", a: b, expression: "x + n" }).values).toEqual(
			Float32Array.of(3),
		);
		expect(() => engine.compute({ device: "cpu", op: "mul", a, b })).toThrow(/finite/i);
		expect(() => engine.compute({ device: "cpu", op: "kernel", a, expression: "x * x" })).toThrow(/finite/i);
		expect(engine.status().backend).toBe("cold");
		expect(opens).toBe(0);
	});

	it("caches unavailable hardware for auto, but never silently satisfies explicit Vulkan on CPU", () => {
		let attempts = 0;
		const engine = new GpuEngine(() => {
			attempts++;
			throw new Error("sensitive compiler path");
		});
		const job: GpuJob = { op: "sum", a: Float32Array.of(4, 5) };
		expect(engine.compute(job)).toEqual({ device: "cpu", values: Float32Array.of(9) });
		expect(engine.status()).toEqual({ backend: "cpu", reason: expect.stringMatching(/initialization/i) });
		expect(engine.status().reason).not.toContain("sensitive");
		expect(engine.compute({ ...job, device: "auto" }).device).toBe("cpu");
		expect(attempts).toBe(1);
		expect(() => engine.compute({ ...job, device: "vulkan" })).toThrow(/Vulkan/);
		expect(attempts).toBe(2);
	});

	it("dispatches only canonical Slang, disposes a failed device and evaluates the same kernel on CPU", () => {
		let received: string | undefined;
		let closes = 0;
		const engine = new GpuEngine(() => ({
			name: "faulting device",
			run(_job, slang) {
				received = slang;
				throw new Error(`sensitive diagnostic: ${slang}`);
			},
			close() {
				closes++;
			},
		}));
		const job: GpuJob = {
			op: "kernel",
			a: Float32Array.of(2, 5),
			b: Float32Array.of(3, 4),
			expression: "x * 2.00 + y - i",
		};
		expect(engine.compute(job)).toEqual({ device: "cpu", values: Float32Array.of(7, 13) });
		expect(received).toBe(compileExpression("x*2+y-i").slang);
		expect(engine.status().reason).toMatch(/execution/i);
		expect(engine.status().reason).not.toContain("sensitive");
		expect(closes).toBe(1);
		expect(engine.warm().backend).toBe("vulkan");
		expect(() => engine.compute({ ...job, device: "vulkan" })).toThrow(/Vulkan/);
		engine.close();
		expect(closes).toBe(2);
		expect(engine.status().backend).toBe("cold");
	});

	it("reuses a warm device across arithmetic errors without returning non-finite data or repeating work on CPU", () => {
		let opens = 0;
		let closes = 0;
		const engine = new GpuEngine(() => {
			opens++;
			return {
				name: "f32 accumulator",
				run({ a }) {
					let sum = 0;
					for (const value of a) sum = Math.fround(sum + value);
					return Float32Array.of(sum);
				},
				close() {
					closes++;
				},
			};
		});
		expect(engine.warm().backend).toBe("vulkan");
		const a = Float32Array.of(3e38, 3e38, -3e38);
		expect(() => engine.compute({ op: "sum", a })).toThrow(/finite/i);
		expect(engine.compute({ op: "sum", a, device: "cpu" }).values).toEqual(Float32Array.of(3e38));
		const result = engine.compute({ op: "sum", a: Float32Array.of(1, 2), device: "vulkan" });
		expect(result).toEqual({ device: "f32 accumulator", values: Float32Array.of(3) });
		expect(opens).toBe(1);
		engine.close();
		engine.close();
		expect(closes).toBe(1);
	});

	it("discards a malformed device result even if releasing the device also fails", () => {
		const engine = new GpuEngine(() => ({
			name: "faulting device",
			run({ a }) {
				return a;
			},
			close() {
				throw new Error("sensitive driver state");
			},
		}));
		const result = engine.compute({ op: "mean", a: Float32Array.of(2, 6) });
		expect(result).toEqual({ device: "cpu", values: Float32Array.of(4) });
		expect(engine.status().reason).toMatch(/cleanup/i);
		expect(engine.status().reason).not.toContain("sensitive");
	});
});
