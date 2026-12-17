// Verify's diagnostic and zero-test heuristics are deliberately permissive. Learning
// requires positive evidence from the selected runner, not a successful command or
// an isolated "pass"/"fail" in its output. Unknown reporters abstain.
const INTERRUPTED =
	/\b(?:unhandled (?:error|rejection|exception)|unhandledpromiserejection|uncaught (?:error|exception)|segmentation fault|fatal error|(?:runner|worker|process) (?:crashed|exited)|test suite failed to run|could not compile|command (?:aborted|cancelled|timed out)|no tests? (?:found|ran|collected)|bail out!|[1-9]\d* errors?\b)/i;

interface Counts {
	passed: number;
	failed: number;
}

function counts(summary: string, total?: string): Counts | undefined {
	let passed = 0;
	let failed = 0;
	let reported = 0;
	const seen = new Set<string>();
	for (const field of summary.split(/, | \| /)) {
		const match = /^(\d{1,9}) (passed|failed|skipped|todo|deselected|xfailed|xpassed|warnings?)$/.exec(field);
		if (!match || seen.has(match[2]!)) return;
		seen.add(match[2]!);
		const n = Number(match[1]);
		if (match[2] === "passed") passed = n;
		if (match[2] === "failed") failed = n;
		reported += n;
	}
	if (total !== undefined && reported !== Number(total)) return;
	return { passed, failed };
}

function jsSummary(output: string, jest: boolean): Counts | undefined {
	const suites = jest ? /^Test Suites: +(.+), (\d+) total$/gm : /^ *Test Files +(.+) \((\d+)\)$/gm;
	const tests = jest ? /^Tests: +(.+), (\d+) total$/gm : /^ *Tests +(.+) \((\d+)\)$/gm;
	const files = suites.exec(output);
	const cases = tests.exec(output);
	if (!files || !cases || files.index >= cases.index || suites.test(output) || tests.test(output)) return;
	const suite = counts(files[1]!, files[2]);
	const test = counts(cases[1]!, cases[2]);
	if (!suite || !test || suite.failed + suite.passed === 0) return;
	if (suite.failed > test.failed || suite.passed > test.passed) return;
	if (suite.failed > 0 !== test.failed > 0) return;
	return test;
}

function rustSummary(output: string): Counts | undefined {
	let passed = 0;
	let failed = 0;
	let running: number | undefined;
	for (const line of output.split("\n")) {
		const start = /^running (\d+) tests?$/.exec(line);
		if (start) {
			if (running !== undefined) return;
			running = Number(start[1]);
		} else if (line.startsWith("test result:")) {
			const result =
				/^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; 0 measured; \d+ filtered(?: out)?; finished in [\d.]+s$/.exec(
					line,
				);
			if (!result || running !== Number(result[2]) + Number(result[3]) + Number(result[4])) return;
			if ((result[1] === "FAILED") !== Number(result[3]) > 0) return;
			passed += Number(result[2]);
			failed += Number(result[3]);
			running = undefined;
		}
	}
	if (running === undefined) return { passed, failed };
}

// nextest's count excludes skipped cases. The workspace script follows a successful
// run with libtest doctests, so also require every started doctest binary to finish.
function nextestSummary(output: string): Counts | undefined {
	const pattern = /^ *Summary +\[ *[\d.]+s\] +(\d+) tests? run: (\d+) passed(?:, (\d+) failed)?, \d+ skipped$/gm;
	const result = pattern.exec(output);
	if (!result || pattern.test(output)) return;
	const passed = Number(result[2]);
	const failed = Number(result[3] ?? 0);
	if (passed + failed !== Number(result[1])) return;
	const docs = rustSummary(output);
	if (docs) return { passed: passed + docs.passed, failed: failed + docs.failed };
}

function summary(command: string, output: string): Counts | undefined {
	if (command === "cargo nextest run" || command === "bun run test:rs") return nextestSummary(output);
	// A package test script may invoke any of the JS reporters. A direct runner
	// must instead match its own reporter, even when a test prints another one.
	if (/^(?:bun run|npm(?: run)?|pnpm(?: run)?|yarn(?: run)?) test(?::[\w-]+)?$/.test(command)) {
		const reporters = [
			/^ *\d+ pass$/m.test(output) && "bun test",
			/^(?:#|ℹ) tests \d+$/m.test(output) && "node --test",
			/^Test Suites:/m.test(output) && "jest",
			/^ *Test Files +/m.test(output) && "vitest",
		].filter(Boolean);
		if (reporters.length !== 1) return;
		command = String(reporters[0]);
	}
	if (/^bun test(?: |$)/.test(command)) {
		// Bun reports filtered cases separately; they are not part of "Ran N tests".
		const result =
			/(?:^|\n) *(\d+) pass\n(?: *(\d+) skip\n)?(?: *(\d+) todo\n)?(?: *\d+ filtered out\n)? *(\d+) fail\n(?: *\d+ expect\(\) calls?\n)?Ran (\d+) tests? across [1-9]\d* files?\. \[[\d.]+(?:ms|s)\]$/.exec(
				output,
			);
		if (!result || /^ *\d+ (?:pass|fail)$/m.test(output.slice(0, result.index))) return;
		const passed = Number(result[1]);
		const failed = Number(result[4]);
		if (passed + failed + Number(result[2] ?? 0) + Number(result[3] ?? 0) !== Number(result[5])) return;
		return { passed, failed };
	}
	if (/^node --test(?: |$)/.test(command)) {
		// A file-level crash can itself be reported as a failed TAP subtest.
		if (/^[ \t]*(?:(?:exitCode|signal):|error: 'test failed')/m.test(output)) return;
		const result =
			/(?:^|\n)(#|ℹ) tests (\d+)\n\1 suites \d+\n\1 pass (\d+)\n\1 fail (\d+)\n\1 cancelled 0\n\1 skipped (\d+)\n\1 todo (\d+)\n\1 duration_ms [\d.]+$/.exec(
				output,
			);
		if (!result || /^(?:#|ℹ) tests /m.test(output.slice(0, result.index))) return;
		const passed = Number(result[3]);
		const failed = Number(result[4]);
		if (passed + failed + Number(result[5]) + Number(result[6]) !== Number(result[2])) return;
		return { passed, failed };
	}
	if (/^cargo test(?: |$)/.test(command)) return rustSummary(output);
	if (command === "unittest") {
		const result = /^Ran (\d+) tests? in [\d.]+s\n\n(OK|FAILED)(?: \(([^)]+)\))?$/m.exec(output);
		if (!result || result.index + result[0].length !== output.length) return;
		const detail = /^(?:failures=(\d+))?(?:, )?(?:skipped=(\d+))?$/.exec(result[3] ?? "");
		if (!detail) return;
		const failed = Number(detail[1] ?? 0);
		const passed = Number(result[1]) - failed - Number(detail[2] ?? 0);
		if (passed >= 0 && (result[2] === "FAILED") === failed > 0) return { passed, failed };
		return;
	}
	// Discovery also uses absolute, optionally shell-quoted, local runner paths.
	const runner = /^(?:(?:'[^']*|\S*)\/)?(pytest|jest|vitest)(?:\.(?:exe|cmd))?'?(?: |$)/.exec(command)?.[1];
	if (runner === "pytest") {
		const result = /(?:^|\n)(?:=+ )?(\d+ [^\n]+) in \d+(?:\.\d+)?s(?: =+)?$/.exec(output);
		if (result && !/^(?:=+ )?\d+ .+ in [\d.]+s/m.test(output.slice(0, result.index))) return counts(result[1]!);
	}
	if (runner === "jest" || runner === "vitest") return jsSummary(output, runner === "jest");
}

/** Verify wraps the intact capture in notices; Bash observes it before that step. */
export function completedOutput(output: string, exitCode: number): string | undefined {
	if (output.length > 1024 * 1024) return;
	let body = Bun.stripANSI(output).replaceAll("\r\n", "\n").trimEnd();
	// Package runners echo the script they ran. A printer can manufacture a
	// perfect-looking reporter footer without invoking any checker.
	if (/^(?:\$|>)\s+(?:echo|printf|cat|true|false|exit)(?:\s|$)/m.test(body)) return;
	if (
		/\b(?:command not found|not recognized as an internal|no such file or directory|missing script|script not found|no module named|command (?:cancelled|aborted|timed out)|segmentation fault|killed by signal|out of memory|keyboardinterrupt|dry[- ]run)\b/i.test(
			body,
		)
	)
		return;
	// Bash closes a failed run with `[exit code N]` (formatExitCodeNotice).
	const notice = /\n\[exit code (\d+)\]$/.exec(body);
	if (notice) {
		if (Number(notice[1]) !== exitCode) return;
		body = body.slice(0, notice.index).trimEnd();
	}
	return body;
}

/** An exit status alone is never evidence that a test ran. */
export function hasExecutedTests(command: string, output: string, exitCode: number): boolean {
	const nextest = command === "cargo nextest run" || command === "bun run test:rs";
	const failureCode = /^cargo test(?: |$)/.test(command) ? 101 : nextest ? 100 : 1;
	if (exitCode !== 0 && exitCode !== failureCode && !(command === "bun run test:rs" && exitCode === 101)) return false;
	let body = completedOutput(output, exitCode);
	if (!body || INTERRUPTED.test(body)) return false;
	const scriptExit = /\nerror: script "[\w:-]+" exited with code (\d+)$/.exec(body);
	if (scriptExit) {
		if (Number(scriptExit[1]) !== exitCode) return false;
		body = body.slice(0, scriptExit.index).trimEnd();
	}
	const result = summary(command, body);
	if (!result || !Number.isSafeInteger(result.passed + result.failed)) return false;
	return result.passed + result.failed > 0 && result.failed > 0 === (exitCode !== 0);
}
