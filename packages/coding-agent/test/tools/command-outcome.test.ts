import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import { Agent, type AgentToolContext } from "@oh-my-soup/pi-agent-core";
import { AsyncJobManager } from "@oh-my-soup/pi-coding-agent/async";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { releaseShellSessions } from "@oh-my-soup/pi-coding-agent/exec/bash-executor";
import { mnemopiBackend } from "@oh-my-soup/pi-coding-agent/mnemopi/backend";
import { getMnemopiSessionState } from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { ArtifactManager } from "@oh-my-soup/pi-coding-agent/session/artifacts";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import { BUILTIN_TOOLS, MemoryRecallTool, MemoryRetainTool, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { BashTool } from "@oh-my-soup/pi-coding-agent/tools/bash";
import { classifyRewardCommand, rewardCommandPassed } from "@oh-my-soup/pi-coding-agent/tools/insight/command-outcome";
import { executeCheck, VerifyTool } from "@oh-my-soup/pi-coding-agent/tools/insight/verify";
import { ToolAbortError } from "@oh-my-soup/pi-coding-agent/tools/tool-errors";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "../helpers/agent-session-setup";

const cwd = path.resolve("workspace");
const passing = " 1 pass\n 0 fail\n 1 expect() calls\nRan 1 test across 1 file. [8.00ms]";
const failing = " 0 pass\n 1 fail\nRan 1 test across 1 file. [11.00ms]";
const types = "bun --cwd=packages/tui run check:types";
const clean = "$ bun check --no-script -p tsconfig.json\n✓ No type errors in 1,484 files [625.63ms]";
const error = `<error file="test/a.ts" line="1" column="1" code="TS2769">No overload matches this call.</error>
Found 1 error in 1 file, checked 1,484 files`;

describe("shell verification scope", () => {
	it("keeps the effective package, language and literal files, not filter/config arguments", () => {
		expect(classifyRewardCommand(types, cwd)).toMatchObject({
			kind: "typecheck",
			cwd: path.join(cwd, "packages/tui"),
			languages: ["ts", "js"],
		});
		const targeted = "bun --cwd 'my package' test -t skip.ts ./test/a.test.ts './test/b c.test.js'";
		expect(classifyRewardCommand(targeted, cwd)).toMatchObject({
			cwd: path.join(cwd, "my package"),
			tests: ["./test/a.test.ts", "./test/b c.test.js"],
		});
		expect(classifyRewardCommand("bun test", cwd)?.tests).toBeUndefined();
		expect(classifyRewardCommand("python -m pytest tests/test_calc.py::test_add", cwd)).toMatchObject({
			languages: ["py"],
			tests: ["tests/test_calc.py"],
		});
		const lint = "'/my project/node_modules/.bin/oxlint' --format=unix ./src/a.ts";
		expect(classifyRewardCommand(lint, cwd)).toMatchObject({
			kind: "diagnostics",
			paths: ["./src/a.ts"],
		});
		expect(classifyRewardCommand("bun run test:rs -- --package core-lib -p util", cwd)).toMatchObject({
			kind: "test",
			packages: ["core-lib", "util"],
			languages: ["rs"],
		});
		expect(classifyRewardCommand("bun run test:rs -- -p core-lib --filterset 'test(parser)'", cwd)).toMatchObject({
			packages: ["core-lib"],
		});
	});

	it("does not accept shell composition or non-executing runner modes even with a plausible summary", () => {
		for (const command of [
			"echo bun test",
			"bun test || echo ok",
			"bun test | tail",
			"bun test (nested)",
			"bun test 2>&1",
			"bun test\necho done",
			"bun test $(echo test.ts)",
			"bun test --help",
			"npm run build --dry-run",
			"tsc --showConfig",
			"eslint --fix foo.ts",
			"cargo test --no-run",
			"cargo test -p 'pi-*'",
			"bun --cwd=x --cwd=y test",
			"python -m pytest --collect-only",
			"bun run incidental-script",
			"vitest --watch",
			"bun test --version",
			"bun test 'broken",
		]) {
			expect(classifyRewardCommand(command, cwd)).toBeUndefined();
			expect(rewardCommandPassed(command, passing, 0)).toBeUndefined();
		}
	});
});

describe("shell verification result", () => {
	it("uses complete runner-specific case counts including package wrappers, not progress or a clean exit alone", () => {
		expect(rewardCommandPassed("bun test", passing, 0)).toBe(true);
		const filtered = passing.replace(" 0 fail", " 2 filtered out\n 0 fail");
		const selected = "bun test ./math.test.ts -t 'add|divide'";
		expect(rewardCommandPassed(selected, filtered, 0)).toBe(true);
		expect(rewardCommandPassed(selected, filtered.replace("Ran 1 test", "Ran 3 tests"), 0)).toBeUndefined();
		expect(rewardCommandPassed("bun run test", `${failing}\nerror: script "test" exited with code 1`, 1)).toBe(false);
		expect(rewardCommandPassed("npm test", "Test Suites: 1 failed, 1 total\nTests: 1 failed, 1 total", 1)).toBe(
			false,
		);
		expect(rewardCommandPassed("python3 -m pytest", "=== 1 failed, 2 passed in 0.09s ===", 1)).toBe(false);
		expect(rewardCommandPassed("python -m unittest", "..\nRan 2 tests in 0.044s\n\nOK", 0)).toBe(true);
		expect(rewardCommandPassed("pytest", passing, 0)).toBeUndefined();
		expect(rewardCommandPassed("bun test", "", 0)).toBeUndefined();
		expect(rewardCommandPassed("npm test", "No tests found, exiting with code 0", 0)).toBeUndefined();
		expect(rewardCommandPassed("npm test", `> cat old.log\n${passing}`, 0)).toBeUndefined();
		expect(rewardCommandPassed("bun test", `${passing}\n[Command aborted]`, 0)).toBeUndefined();
		expect(rewardCommandPassed("bun test", `command not found\n${failing}`, 1)).toBeUndefined();
	});

	it("requires executed Rust tests and completed doctests, not a skipped Rust task or compiler failure", () => {
		const success = "     Summary [   0.003s] 2 tests run: 2 passed, 4 skipped";
		const failure = "     Summary [   0.003s] 2 tests run: 1 passed, 1 failed, 4 skipped";
		const docs =
			"running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s";
		expect(rewardCommandPassed("bun run test:rs", `${success}\n${docs}`, 0)).toBe(true);
		expect(rewardCommandPassed("cargo nextest run", failure, 100)).toBe(false);
		expect(rewardCommandPassed("bun run test:rs", "Skipping test:rs: no Rust-affecting change", 0)).toBeUndefined();
		expect(rewardCommandPassed("cargo nextest run", failure.replace("2 tests", "3 tests"), 100)).toBeUndefined();
		expect(rewardCommandPassed("bun run test:rs", `${success}\nrunning 1 test`, 0)).toBeUndefined();
		expect(rewardCommandPassed("cargo test", "error: could not compile crate", 101)).toBeUndefined();
	});

	it("counts compiler, build and lint results only with compatible exits and recognizable reports", () => {
		expect(rewardCommandPassed(types, clean, 0)).toBe(true);
		const wrapped = `${error}\n\n[exit code 1]`;
		expect(rewardCommandPassed(types, wrapped, 1)).toBe(false);
		const diagnostic = "src/a.ts(2,9): error TS2322: Type 'number' is not assignable to type 'string'.";
		expect(rewardCommandPassed("bun check", diagnostic, 2)).toBe(false);
		expect(rewardCommandPassed("bun run build:native", "Bindings build complete.", 0)).toBe(true);
		expect(rewardCommandPassed("npm run build", '✘ [ERROR] Could not resolve "./missing"', 1)).toBe(false);
		const built = "   Finished `dev` profile [unoptimized + debuginfo] target(s) in 4.25s";
		expect(rewardCommandPassed("cargo build", built, 0)).toBe(true);
		const mismatch = "error[E0308]: mismatched types\n --> src/lib.rs:3:15";
		expect(rewardCommandPassed("cargo check", mismatch, 101)).toBe(false);
		const lint = "Found 0 warnings and 0 errors.\nFinished in 4ms on 12 files with 93 rules.";
		expect(rewardCommandPassed("bun run lint", lint, 0)).toBe(true);
		expect(rewardCommandPassed("eslint src/foo.ts", "  1:4  error  'x' is not defined  no-undef", 1)).toBe(false);
		expect(rewardCommandPassed("ruff check --output-format=json foo.py", "[]", 0)).toBe(true);
		expect(rewardCommandPassed("mypy foo.py", "foo.py:5: error: Missing return statement", 1)).toBe(false);
	});

	it("abstains on missing tools, unrelated output, empty scripts, inconsistent or interrupted diagnostics", () => {
		expect(rewardCommandPassed(types, "", 0)).toBeUndefined();
		expect(
			rewardCommandPassed("bun run build", "$ echo 'Compiled successfully'\nCompiled successfully", 0),
		).toBeUndefined();
		expect(rewardCommandPassed(types, "$ bun check --no-script -p tsconfig.json", 0)).toBeUndefined();
		expect(rewardCommandPassed("bun run lint", "lint passed", 0)).toBeUndefined();
		expect(rewardCommandPassed("npm run build", 'npm error Missing script: "build"', 1)).toBeUndefined();
		expect(rewardCommandPassed(types, `${error}\n[Command timed out after 4 seconds]`, 1)).toBeUndefined();
		expect(rewardCommandPassed(types, error, 0)).toBeUndefined();
		expect(rewardCommandPassed(types, clean, 137)).toBeUndefined();
		expect(rewardCommandPassed("cargo build", "error: failed to download a dependency", 101)).toBeUndefined();
	});
});

it("observes a local completion once, leaving explicit Verify to own its nested Bash call", async () => {
	await using root = await TempDir.create("@shell-evidence-");
	const auth = createInMemoryAuthStorage();
	const jobs = new AsyncJobManager({});
	const artifacts = new ArtifactManager(root.join("artifacts"), null);
	const settings = Settings.isolated({
		"memory.backend": "mnemopi",
		"mnemopi.dbPath": root.join("bank.db"),
		"mnemopi.scoping": "global",
		"mnemopi.noEmbeddings": true,
		"mnemopi.llmMode": "none",
		"mnemopi.autoRetain": false,
		"mnemopi.contradictionMode": "off",
		"bashInterceptor.enabled": false,
		"tools.approval": { bash: "allow", read: "allow" },
	});
	const session = new AgentSession({
		agent: new Agent({ initialState: { systemPrompt: [], tools: [], messages: [] } }),
		sessionManager: SessionManager.inMemory(root.path()),
		modelRegistry: new ModelRegistry(auth, undefined, { ignoreLocalModelConfig: true }),
		settings,
	});
	try {
		await mnemopiBackend.start({
			session,
			settings,
			modelRegistry: session.modelRegistry,
			agentDir: root.path(),
			taskDepth: 0,
		});
		const rewards = getMnemopiSessionState(session)?.rewards;
		if (!rewards) throw new Error("Missing local reward owner");
		const tools: ToolSession = {
			settings,
			cwd: root.path(),
			hasUI: false,
			asyncJobManager: jobs,
			timedPromotion: false,
			getSessionFile: () => null,
			getSessionSpawns: () => null,
			getSessionId: () => session.sessionId,
			getMnemopiSessionState: () => getMnemopiSessionState(session),
			getArtifactManager: () => artifacts,
			getArtifactsDir: () => artifacts.dir,
			allocateOutputArtifact: () => artifacts.allocatePath(),
		};
		const bash = new BashTool(tools);
		const bridged = (await BUILTIN_TOOLS.bash(tools)) ?? undefined;
		tools.getToolForEvalBridge = name => (name === "bash" ? bridged : undefined);
		const command = "bun test ./math.test.ts";
		const file = root.join("math.ts");
		const before = "export const answer = 0;";
		const after = "export const answer = 42;";
		await Bun.write(file, before);
		const suite = root.join("math.test.ts");
		const test = `import { test, expect } from "bun:test";
import { answer } from "./math";
test("answer", () => expect(answer).toBe(42));`;
		await Bun.write(suite, test);
		rewards.recordChange({ path: file, before: null, after: before, tool: "write" });
		const nested = await executeCheck(tools, { kind: "explicit", cwd: ".", command }, undefined);
		expect(nested.failed).toBe(true);
		expect(rewards.stats().outcomes).toBe(0);
		await new VerifyTool(tools).execute("explicit", { commands: [command] });
		expect(rewards.stats()).toMatchObject({ outcomes: 1, successes: 0 });
		await Bun.write(file, after);
		rewards.recordChange({ path: file, before, after, tool: "edit" });
		// An incoming message promotes the run to a job at once.
		const steering = new AbortController();
		steering.abort();
		const pending = await bash.execute("background", { command }, undefined, undefined, {
			toolCall: {
				batchId: "background",
				total: 1,
				index: 0,
				toolCalls: [{ name: "bash", id: "background" }],
				steeringSignal: steering.signal,
			},
		} as AgentToolContext);
		const job = jobs.getJob(pending.details!.async!.jobId)!;
		await job.promise;
		expect(job.status).toBe("completed");
		expect(rewards.stats()).toMatchObject({ outcomes: 2, successes: 1 });
		await bash.execute("repeat", { command });
		expect(rewards.stats().outcomes).toBe(2);

		const final = "export const answer = 40 + 2;";
		await Bun.write(file, final);
		rewards.recordChange({ path: file, before: after, after: final, tool: "edit" });
		const controller = new AbortController();
		// The source and suite both pass at this point, so an ignored abort would be observable.
		// Abort on the first real output frame. Even if the process has already
		// exited by the time the sink flushes, its result must not earn credit.
		try {
			await bash.execute("cancel", { command }, controller.signal, () => controller.abort());
		} catch (error) {
			if (!(error instanceof ToolAbortError)) throw error;
		}
		expect(controller.signal.aborted).toBe(true);
		expect(rewards.stats().outcomes).toBe(2);

		// The pre-cap stream keeps the complete report even when a long line spills.
		await Bun.write(suite, `console.log("noise".repeat(30000));\n${test}`);
		const completed = await bash.execute("foreground", { command });
		expect(completed.isError).not.toBe(true);
		expect(rewards.stats()).toMatchObject({ outcomes: 3, successes: 2 });

		// A caller can quote a pattern without introducing a pipeline. A recalled
		// invocation does not need Markdown delimiters to be used verbatim.
		const query = "ottercache eviction";
		const content = `For ${query} call cache.evictExpiredEntries() before insertion.`;
		await new MemoryRetainTool(tools).execute("retain", { items: [{ content, scope: "project" }] });
		await new MemoryRecallTool(tools).execute("recall", { query });
		const update = "export function insert(cache) { cache.evictExpiredEntries(); cache.insert(); }";
		await Bun.write(file, update);
		rewards.recordChange({ path: file, before: final, after: update, tool: "edit" });
		await Bun.write(
			suite,
			`import { test, expect } from "bun:test";
import { insert } from "./math";
test("evict", () => {
	const calls = [];
	insert({ evictExpiredEntries() { calls.push("evict") }, insert() { calls.push("insert") } });
	expect(calls).toEqual(["evict", "insert"]);
});
test("unselected", () => { throw Error("unexpected test"); });`,
		);
		const selected = await bash.execute("filtered", { command: `${command} -t 'evict|expire'` });
		expect(selected.isError).not.toBe(true);
		expect(rewards.stats()).toMatchObject({
			outcomes: 4,
			successes: 3,
			memoryOutcomes: 1,
			eligibleMemoryOutcomes: 1,
		});

		// A different receiver with the same method name is not reuse.
		const other = root.join("other.ts");
		const unrelated = "export function cleanup(pool) { return pool.evictExpiredEntries(42); }";
		await Bun.write(other, unrelated);
		rewards.recordChange({ path: other, before: null, after: unrelated, tool: "write" });
		await Bun.write(
			suite,
			`import { test, expect } from "bun:test";
import { cleanup } from "./other";
test("cleanup", () => expect(cleanup({ evictExpiredEntries: n => n })).toBe(42));`,
		);
		await bash.execute("different-receiver", { command });
		expect(rewards.stats()).toMatchObject({ outcomes: 5, successes: 4, memoryOutcomes: 1 });

		// A fresh two-source test actually exercises the delivered API with different arguments and formatting.
		const sweep = root.join("sweep.ts");
		const clock = root.join("clock.ts");
		const sweepCode = "export function sweep(cache, now) { return cache\n ?.evictExpiredEntries (now); }";
		const clockCode = "export const now = 42;";
		await Bun.write(sweep, sweepCode);
		await Bun.write(clock, clockCode);
		rewards.recordChange({ path: sweep, before: null, after: sweepCode, tool: "write" });
		rewards.recordChange({ path: clock, before: null, after: clockCode, tool: "write" });
		await Bun.write(
			suite,
			`import { test, expect } from "bun:test";
import { sweep } from "./sweep";
import { now } from "./clock";
test("sweep", () => expect(sweep({ evictExpiredEntries: n => n + 1 }, now)).toBe(43));`,
		);
		await bash.execute("batch", { command });
		expect(rewards.stats()).toMatchObject({
			outcomes: 6,
			successes: 5,
			memoryOutcomes: 2,
			eligibleMemoryOutcomes: 1,
		});
	} finally {
		await jobs.dispose();
		releaseShellSessions(session.sessionId);
		await session.dispose();
		auth.close();
	}
}, 30_000);
