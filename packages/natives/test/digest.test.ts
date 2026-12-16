import { describe, expect, test } from "bun:test";
import { countTokens, digestOutput, Encoding } from "@oh-my-soup/pi-natives";

describe("digestOutput", () => {
	test("the complete report, including omission notices, fits a Unicode token budget", async () => {
		const text = Array.from(
			{ length: 120 },
			(_, i) => `error: 依存先「${String.fromCodePoint(0x4e00 + i)}」が見つかりません: 𐐷`,
		).join("\n");
		for (const budget of [64, 127]) {
			const report = await digestOutput({ text, budget });
			expect(report.omitted).toBeGreaterThan(0);
			expect(report.text).toContain("依存先");
			expect(report.text).not.toContain("\uFFFD");
			expect(countTokens(report.text, Encoding.O200kBase)).toBeLessThanOrEqual(budget);
		}
	});

	test("compare defaults to a baseline-to-current delta and preserves resolved group IDs", async () => {
		const common = "error: connection refused\n";
		const resolved = "error: certificate expired";
		const compare = common + resolved;
		const text = `${common.repeat(3)}error: storage unavailable`;
		const delta = await digestOutput({ text, compare });
		expect(delta.text).toContain("1 -> 3 (+2)");
		expect(delta.text).toContain("new #2");
		expect(delta.text).toContain("storage unavailable");
		expect(delta.text).toContain("resolved baseline #2");
		const original = await digestOutput({ text: compare, mode: "expand", group: 2 });
		expect(original.text).toContain(resolved);
	});

	test("expansion seeks by occurrence and returns original, not normalized, text", async () => {
		const first = "2025-01-01T00:00:01Z ERROR connection refused";
		const second = "2025-01-01T00:00:02Z ERROR connection refused";
		const text = `${first}\n${second}`;
		const summary = await digestOutput({ text });
		expect(summary.groups).toBe(1);
		expect(summary.text).toContain("#1");
		const expanded = await digestOutput({ text, mode: "expand", group: 1, offset: 1 });
		expect(expanded.text).toContain(second);
		expect(expanded.text).not.toContain(first);
	});

	test("automatic presentation skips machine output even for noisy build commands", async () => {
		const diagnostic = "error[E0308]: mismatched types";
		const command = "cargo build";
		const text = `${diagnostic}\n`.repeat(500);
		const payload = JSON.stringify({ diagnostics: Array.from({ length: 500 }, () => diagnostic) });
		expect((await digestOutput({ text: payload, command })).eligible).toBe(false);
		expect((await digestOutput({ text, command })).eligible).toBe(true);
		const json = JSON.stringify({ reason: "compiler-message", message: { rendered: diagnostic } });
		const stream = `${json}\n`.repeat(500);
		expect((await digestOutput({ text: stream, command })).eligible).toBe(false);
		expect((await digestOutput({ text, command: "cargo build --message-format=json" })).eligible).toBe(false);
	});

	test("both sources are capped by UTF-8 bytes rather than JavaScript length", async () => {
		const oversized = "界".repeat(Math.floor((8 * 1024 * 1024) / 3) + 1);
		await expect(digestOutput({ text: oversized })).rejects.toThrow("8 MiB");
		await expect(digestOutput({ text: "", compare: oversized })).rejects.toThrow("8 MiB");
	});

	test("pre-aborted signals and expired deadlines reject instead of returning partial output", async () => {
		const text = "error: broken build";
		await expect(digestOutput({ text, signal: AbortSignal.abort() })).rejects.toThrow("Aborted: Signal");
		await expect(digestOutput({ text, timeoutMs: 0 })).rejects.toThrow("Aborted: Timeout");
	});
});
