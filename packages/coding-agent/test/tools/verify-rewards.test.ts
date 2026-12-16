import { describe, expect, it } from "bun:test";
import { hasExecutedTests } from "@oh-my-soup/pi-coding-agent/tools/insight/test-outcome";

const bun = "bun test ./math.test.ts";
const passing = " 1 pass\n 0 fail\n 1 expect() calls\nRan 1 test across 1 file. [8.00ms]";
const failing = " 0 pass\n 1 fail\nRan 1 test across 1 file. [11.00ms]";
const node = "node --test ./math.test.js";
const tap = "# tests 2\n# suites 0\n# pass 1\n# fail 1\n# cancelled 0\n# skipped 0\n# todo 0\n# duration_ms 16.89";
const rust = "cargo test --quiet";
const libtest =
	"running 1 test\n.\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s";

describe("verification reward evidence", () => {
	it("requires executed cases and the matching runner exit, including all-failed Bun runs", () => {
		expect(hasExecutedTests(bun, `${passing}\n\nWall time: 1.21 seconds`, 0)).toBe(true);
		expect(hasExecutedTests(bun, `${failing}\n\nCommand exited with code 1`, 1)).toBe(true);
		expect(hasExecutedTests(bun, passing, 1)).toBe(false);
		expect(hasExecutedTests(bun, failing, 0)).toBe(false);
		expect(hasExecutedTests(bun, failing, 137)).toBe(false);
		expect(hasExecutedTests(bun, `${failing}\n\nCommand exited with code 127`, 1)).toBe(false);
	});

	it("does not reward a start, an empty or skipped run, a forged count, or multiple inconsistent summaries", () => {
		expect(hasExecutedTests(bun, "running 3 tests\n3 passed", 0)).toBe(false);
		expect(hasExecutedTests(bun, " 0 pass\n 0 fail\nRan 0 tests across 1 file. [2.00ms]", 0)).toBe(false);
		expect(hasExecutedTests(bun, " 0 pass\n 1 skip\n 0 fail\nRan 1 test across 1 file. [2.00ms]", 0)).toBe(false);
		expect(hasExecutedTests(bun, passing.replace("1 pass", "2 pass"), 0)).toBe(false);
		expect(hasExecutedTests(bun, `${failing}\n${passing}`, 0)).toBe(false);
		expect(hasExecutedTests("bun run typecheck", passing, 0)).toBe(false);
		expect(hasExecutedTests(bun, `Unhandled error between tests\n${failing}`, 1)).toBe(false);
	});

	it("distinguishes a node:test assertion from cancelled cases and file-level crashes", () => {
		expect(hasExecutedTests(node, `TAP version 13\nnot ok 2 - divides\n1..2\n${tap}`, 1)).toBe(true);
		expect(hasExecutedTests(node, tap.replace("pass 1", "pass 0").replace("cancelled 0", "cancelled 1"), 1)).toBe(
			false,
		);
		expect(hasExecutedTests(node, `not ok 2 - math.test.js\n  exitCode: 1\n${tap}`, 1)).toBe(false);
	});

	it("requires passing or failing pytest cases, not collection outcomes or expected failures", () => {
		const command = "'/my project/.venv/bin/pytest' -q ./test_math.py";
		expect(hasExecutedTests(command, "=== 1 failed, 2 passed, 1 skipped in 0.02s ===", 1)).toBe(true);
		expect(hasExecutedTests(command, "1 skipped, 1 xfailed in 0.02s", 0)).toBe(false);
		expect(hasExecutedTests(command, "1 failed, 1 error in 0.02s", 1)).toBe(false);
	});

	it("checks suite and case summaries together for Jest and Vitest", () => {
		const jest = "jest --runTestsByPath ./math.test.ts";
		const vitest = "/work/node_modules/.bin/vitest run ./math.test.ts";
		const suite = "Test Suites: 1 failed, 1 total\nTests:       1 failed, 2 passed, 3 total\nSnapshots:   0 total";
		const files = " Test Files  1 passed (1)\n      Tests  2 passed | 1 skipped (3)\n   Duration  1.23s";
		expect(hasExecutedTests(jest, suite, 1)).toBe(true);
		expect(hasExecutedTests(vitest, files, 0)).toBe(true);
		expect(hasExecutedTests(jest, suite.replace("1 failed, 2 passed", "3 passed"), 1)).toBe(false);
		expect(hasExecutedTests(vitest, files.replace("(3)", "(4)"), 0)).toBe(false);
		expect(hasExecutedTests(vitest, `Unhandled Rejection\n${files}`, 0)).toBe(false);
	});

	it("requires every Rust test binary to finish, even after a completed test group", () => {
		const failure = libtest.replace("ok. 1 passed; 0 failed", "FAILED. 0 passed; 1 failed");
		expect(hasExecutedTests(rust, `${libtest}\n\n${failure}`, 101)).toBe(true);
		expect(hasExecutedTests(rust, `${libtest}\n\nrunning 2 tests`, 0)).toBe(false);
		expect(
			hasExecutedTests(rust, libtest.replace("1 passed; 0 failed; 0 ignored", "0 passed; 0 failed; 1 ignored"), 0),
		).toBe(false);
	});
});
