import { describe, expect, it } from "bun:test";
import { compileExpression } from "../src/gpu/expression";

describe("GPU kernel expressions", () => {
	it("uses per-lane inputs, zero for omitted y, and the current dispatch length", () => {
		const kernel = compileExpression("-x + y * 2 + (i + 1) / n");
		const a = Float32Array.of(4, -2);
		expect(kernel.run(a, Float32Array.of(2, 3))).toEqual(Float32Array.of(0.5, 9));
		expect(kernel.run(Float32Array.of(3))).toEqual(Float32Array.of(-2));
		expect(a).toEqual(Float32Array.of(4, -2));
	});

	it("preserves grouping in Slang and rounds each arithmetic operation to f32", () => {
		const kernel = compileExpression("x + y - x");
		expect(kernel.slang).toBe("((x + y) - x)");
		expect(kernel.run(Float32Array.of(16777216), Float32Array.of(1))[0]).toBe(0);
		expect(compileExpression("x + (y - x)").slang).toBe("(x + (y - x))");
	});

	it("normalizes decimal variants to the same typed Slang literal and CPU value", () => {
		const kernel = compileExpression(" \n +00075.00E-2\t");
		expect(kernel.slang).toBe(compileExpression(".75").slang);
		expect(kernel.slang).toMatch(/^\d+\.\d+(?:e[+-]?\d+)?f$/);
		expect(kernel.run(Float32Array.of(0))[0]).toBe(0.75);
	});

	it("evaluates only the selected branch of nested comparisons", () => {
		const kernel = compileExpression("(x < 0) ? sqrt(-x) : x == 0 ? 42 : 1 / x");
		expect(kernel.run(Float32Array.of(-9, 0, 4))).toEqual(Float32Array.of(3, 42, 0.25));
		expect(compileExpression("sqrt(x) > 0 ? 5 : 6").run(Float32Array.of(-1, 1))).toEqual(Float32Array.of(6, 5));
	});

	it("composes scalar intrinsics with the specified argument order", () => {
		const kernel = compileExpression("clamp(pow(abs(x), 2), min(y, 2), max(3, y))");
		expect(kernel.run(Float32Array.of(-2, 0, 5), Float32Array.of(5, 1, 4))).toEqual(Float32Array.of(4, 1, 4));
		const wave = compileExpression("tanh(sin(x) + cos(y)) + log(exp(x)) + ceil(y) - floor(y)");
		expect(wave.run(Float32Array.of(1), Float32Array.of(0.5))[0]).toBeCloseTo(
			Math.tanh(Math.sin(1) + Math.cos(0.5)) + 2,
		);
	});

	it("rejects statements, memory access, directives, unknown names and hidden trailing input", () => {
		for (const source of [
			"x; return y",
			"a[i]",
			"x.y",
			"++x",
			"x = 1",
			"x /* comment */",
			'#include "file"\nx',
			"import module",
			"while (x) {}",
			"constructor(x)",
			"__proto__",
			"x\0y",
			"x 1",
		]) {
			expect(() => compileExpression(source)).toThrow();
		}
	});

	it("rejects incomplete tokens, invalid call arity and mixing floats with predicates", () => {
		for (const source of [
			" ",
			"1e-",
			"0x10",
			"(x",
			"x+",
			"x()",
			"sin()",
			"min(x)",
			"abs(x,y)",
			"clamp(x,0,1,2)",
			"x < y",
			"x ? y : 1",
			"(x < y) + 1",
			"abs(x == y)",
			"x < y < n ? x : y",
			"x != y ? x : i >= n",
			"x > 0 ? 1",
		]) {
			expect(() => compileExpression(source)).toThrow();
		}
	});

	it("bounds raw length, recursive syntax and the total operation count independently", () => {
		expect(() => compileExpression("x".padEnd(1025))).toThrow(/length|1024/);
		expect(() => compileExpression(`${"(".repeat(33)}x${")".repeat(33)}`)).toThrow(/depth|nest/i);
		expect(() => compileExpression(`${"- ".repeat(500)}x`)).toThrow(/depth|nest/i);
		let tree = "x";
		for (let depth = 0; depth < 7; depth++) tree = `(${tree}+${tree})`;
		expect(compileExpression(`-${tree}`).run(Float32Array.of(1))[0]).toBe(-128);
		expect(() => compileExpression(`-${tree}+x`)).toThrow(/operations/i);
	});

	it("rejects nonfinite f32 literals, inputs and computed results rather than serializing null", () => {
		for (const literal of ["NaN", "Infinity", "1e309", "3.5e38"]) {
			expect(() => compileExpression(literal)).toThrow();
		}
		const a = Float32Array.of(1, 0);
		expect(() => compileExpression("x").run(a, Float32Array.of(1))).toThrow();
		expect(() => compileExpression("x").run(a, Float32Array.of(0, Number.NaN))).toThrow(/finite/i);
		for (const source of ["sqrt(-x)", "1 / x", "x * 3e38 * 2"]) {
			expect(() => compileExpression(source).run(a)).toThrow(/finite/i);
		}
	});
});
