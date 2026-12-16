import { expect, it } from "bun:test";
import { LinearEngine } from "../src/inference/linear";

function oracle(x: Float32Array, weight: Float32Array, inputs: number, bias?: Float32Array) {
	const rows = x.length / inputs;
	const outputs = weight.length / inputs;
	const y = new Float32Array(rows * outputs);
	for (let row = 0; row < rows; row++) {
		for (let col = 0; col < outputs; col++) {
			let sum = 0;
			for (let k = 0; k < inputs; k++) sum = Math.fround(sum + x[row * inputs + k] * weight[col * inputs + k]);
			y[row * outputs + col] = sum + (bias?.[col] ?? 0);
		}
	}
	return y;
}

it("projects contiguous rows from offset views into caller storage with and without bias", () => {
	const engine = new LinearEngine("cpu");
	const weight = new Float32Array([900, 1, -2, 3, 4, 5, -6, 901]).subarray(1, 7);
	const bias = new Float32Array([902, 11, -8, 903]).subarray(1, 3);
	const x = new Float32Array([904, 1, 2, 3, 4, -5, 6, 7, 8, 9, 905]).subarray(1, 10);
	const expected = oracle(x, weight, 3, bias);
	const affine = engine.linear(weight, 3, 2, bias);
	const plain = engine.linear(new Float32Array([2, -3]), 2, 1);
	engine.prepare();
	try {
		expect(engine.device).toBe("cpu");
		const storage = new Float32Array(8).fill(-11);
		const out = storage.subarray(1, 7);
		expect(affine(x, out)).toBe(out);
		expect(out).toEqual(expected);
		expect(storage[0]).toBe(-11);
		expect(storage[7]).toBe(-11);
		expect(plain(out)).toEqual(oracle(expected, new Float32Array([2, -3]), 2));
		expect(affine(new Float32Array())).toEqual(new Float32Array());
		// A partially overlapping destination must not destroy unread rows.
		expect(affine(x, x.subarray(2, 8))).toEqual(expected);
	} finally {
		engine.close();
	}
});

for (const dtype of ["fp32", "fp16", "auto"]) {
	it(`keeps ${dtype} odd-width rows separate and accumulates in fp32`, () => {
		const engine = new LinearEngine("cpu", dtype);
		const project = engine.linear(new Float32Array([2049, 1, -2048, 1, -2, 4]), 3, 2);
		engine.prepare();
		try {
			const y = project(new Float32Array([1, 1, 1, -1, 2, 1]));
			const first = dtype === "fp32" ? 2049 : 2048;
			expect(y).toEqual(new Float32Array([first + 1 - 2048, 3, -first + 2 - 2048, -1]));
		} finally {
			engine.close();
		}
	});
}

for (const [dtype, bits] of [
	["q8", 8],
	["int8", 8],
	["uint8", 8],
	["q4", 4],
	["q4f16", 4],
	["q2", 2],
	["q2f16", 2],
	["q1", 1],
	["q1f16", 1],
] as const) {
	it(`matches an unpacked ${dtype} oracle for full, constant and short groups`, () => {
		const engine = new LinearEngine("cpu", dtype);
		const inputs = 67;
		const outputs = 5;
		const mask = (1 << bits) - 1;
		const bias = new Float32Array([1, 2, -3, 4, -5]);
		const weight = new Float32Array(inputs * outputs);
		const decoded = new Float32Array(weight.length);
		// Pin the endpoints of each known range. Interior codes are displaced
		// by a quarter step, so unquantized weights cannot pass this oracle.
		for (let i = 0; i < weight.length; i++) {
			const col = Math.floor(i / inputs);
			const k = i % inputs;
			const group = Math.floor(k / 32);
			const offset = col - 3 * group;
			const step = col === 2 ? 0 : (group + 1) / 16;
			const code = k % 32 === 0 ? 0 : k % 32 === 1 ? mask : (k * 13 + col) & mask;
			decoded[i] = offset + code * step;
			weight[i] = decoded[i] + (k % 32 < 2 ? 0 : code === mask ? -0.25 : 0.25) * step;
		}
		const x = Float32Array.from({ length: inputs * 6 }, (_, i) => (i % 11) - 5);
		const expected = oracle(x, decoded, inputs, bias);
		const project = engine.linear(weight, inputs, outputs, bias);
		const scalar = engine.linear(new Float32Array([1]), 1, 1);
		engine.prepare();
		try {
			expect(project(x)).toEqual(expected);
			expect(project(x.subarray(0, inputs))).toEqual(expected.subarray(0, outputs));
			expect(scalar(new Float32Array([2049]))[0]).toBe(dtype.endsWith("f16") ? 2048 : 2049);
		} finally {
			engine.close();
		}
	});
}

it("uses the signed NormalFloat codebook and independent absolute scales for bnb4", () => {
	const engine = new LinearEngine("cpu", "bnb4");
	const project = engine.linear(new Float32Array([2, -0.2, 0, -1, 0.1, 0]), 3, 2);
	engine.prepare();
	try {
		const y = project(new Float32Array([0, 1, 0, 1, 0, 1]));
		expect(y[0]).toBeCloseTo(-2 * 0.09105004, 6);
		expect(y[1]).toBeCloseTo(0.0795803, 6);
		expect(y.subarray(2)).toEqual(new Float32Array([2, -1]));
	} finally {
		engine.close();
	}
});

it("rejects invalid shapes and projections outside the prepared lifetime", () => {
	expect(() => new LinearEngine("cpu", "unknown")).toThrow(/dtype/);
	const engine = new LinearEngine("cpu");
	const weight = new Float32Array(6);
	for (const [inputs, outputs] of [
		[0, 2],
		[1.5, 4],
		[3, 3],
		[-2, -3],
	]) {
		expect(() => engine.linear(weight, inputs, outputs)).toThrow(/shape/);
	}
	expect(() => engine.linear(weight, 3, 2, new Float32Array(3))).toThrow(/bias/);
	const project = engine.linear(weight, 3, 2);
	const x = new Float32Array(3);
	expect(() => project(x)).toThrow(/prepared/);
	engine.prepare();
	expect(() => engine.prepare()).toThrow(/prepared/);
	expect(() => engine.linear(weight, 3, 2)).toThrow(/prepare/);
	expect(() => project(new Float32Array(4))).toThrow(/input/);
	expect(() => project(x, new Float32Array(3))).toThrow(/output/);
	engine.close();
	engine.close();
	expect(() => project(x)).toThrow(/closed/);
});

it("retains packed CPU weights on auto failure but never silently substitutes CPU for Vulkan", () => {
	const saved = process.env.SLANG_DIR;
	// A regular file cannot contain the SDK, regardless of the host's PATH.
	process.env.SLANG_DIR = import.meta.path;
	const auto = new LinearEngine("auto", "q4");
	const explicit = new LinearEngine("vulkan", "q4");
	try {
		const project = auto.linear(new Float32Array([1, 2]), 2, 1);
		auto.prepare();
		expect(auto.device).toBe("cpu");
		expect(project(new Float32Array([4, 3]))[0]).toBe(10);
		const rejected = explicit.linear(new Float32Array([1, 2]), 2, 1);
		expect(() => explicit.prepare()).toThrow(/Slang compiler/);
		expect(() => rejected(new Float32Array([4, 3]))).toThrow(/prepared/);
	} finally {
		auto.close();
		explicit.close();
		if (saved === undefined) delete process.env.SLANG_DIR;
		else process.env.SLANG_DIR = saved;
	}
});

// Optional hardware coverage uses no model files. Both kernels run with
// incomplete tiles; the long batch must reuse the mapped input/output region.
const hardware = process.env.PI_TINY_DEVICE === "vulkan";
for (const dtype of ["fp32", "fp16", "q8", "q4f16", "bnb4", "q2", "q1"]) {
	it.skipIf(!hardware)(
		`matches CPU for ${dtype} Vulkan vector and block kernels`,
		() => {
			const cpu = new LinearEngine("cpu", dtype);
			const gpu = new LinearEngine("vulkan", dtype);
			try {
				const weight = Float32Array.from({ length: 67 * 35 }, (_, i) => Math.sin(i) / 16);
				const bias = Float32Array.from({ length: 35 }, (_, i) => i / 8);
				const reference = cpu.linear(weight.slice(), 67, 35, bias);
				const project = gpu.linear(weight, 67, 35, bias);
				cpu.prepare();
				gpu.prepare();
				for (const rows of [1, 4, 5, 131]) {
					const x = Float32Array.from({ length: rows * 67 }, (_, i) => Math.cos(i));
					const expected = reference(x);
					const actual = project(x);
					let maxError = 0;
					for (let i = 0; i < actual.length; i++) maxError = Math.max(maxError, Math.abs(actual[i] - expected[i]));
					expect(maxError).toBeLessThan(0.00001);
				}
			} finally {
				gpu.close();
				cpu.close();
			}
		},
		30_000,
	);
}

it.skipIf(!hardware)(
	"splits a vocabulary across Vulkan weight bindings and input batches",
	() => {
		const inputs = 129;
		const outputs = 262_145;
		const weight = new Float32Array(inputs * outputs);
		const bias = new Float32Array(outputs);
		for (let j = 0; j < outputs; j++) {
			weight[j * inputs + (j % inputs)] = 1;
			bias[j] = j;
		}
		const engine = new LinearEngine("vulkan", "fp32");
		try {
			const project = engine.linear(weight, inputs, outputs, bias);
			engine.prepare();
			const x = Float32Array.from({ length: 7 * inputs }, (_, i) => i);
			const out = project(x);
			for (let i = 0; i < out.length; i++) {
				const j = i % outputs;
				const expected = j + Math.floor(i / outputs) * inputs + (j % inputs);
				if (out[i] !== expected) throw new Error(`Output ${i}: expected ${expected}, got ${out[i]}`);
			}
		} finally {
			engine.close();
		}
	},
	60_000,
);
