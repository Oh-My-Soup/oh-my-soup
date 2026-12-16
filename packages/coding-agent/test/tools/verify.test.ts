import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import type { Message } from "@oh-my-soup/pi-ai";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { ArtifactManager } from "@oh-my-soup/pi-coding-agent/session/artifacts";
import { BUILTIN_TOOLS, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { readDigestArtifact } from "@oh-my-soup/pi-coding-agent/tools/insight/digest-artifacts";
import { readVerification } from "@oh-my-soup/pi-coding-agent/tools/insight/evidence";
import { VerifyTool } from "@oh-my-soup/pi-coding-agent/tools/insight/verify";
import { TempDir } from "@oh-my-soup/pi-utils";

function sessionFor(cwd: string, bashPolicy?: "allow" | "deny"): ToolSession {
	return {
		cwd,
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		settings: Settings.isolated({
			"bash.autoBackground.enabled": false,
			...(bashPolicy && { "tools.approval": { bash: bashPolicy } }),
		}),
	};
}

function text(result: AgentToolResult): string {
	return result.content.find(block => block.type === "text")!.text;
}

async function participant(
	dir: TempDir,
	artifacts: ArtifactManager,
	agent: string,
	bashPolicy: "allow" | "deny" = "allow",
) {
	const session = sessionFor(dir.absolute(), bashPolicy);
	session.getAgentId = () => agent;
	session.getArtifactsDir = () => artifacts.dir;
	session.getArtifactManager = () => artifacts;
	session.allocateOutputArtifact = name => artifacts.allocatePath(name);
	const bash = (await BUILTIN_TOOLS.bash(session)) ?? undefined;
	session.getToolForEvalBridge = name => (name === "bash" ? bash : undefined);
	return { tool: new VerifyTool(session), session };
}

async function project(dir: TempDir) {
	await Bun.write(dir.join("package.json"), JSON.stringify({ scripts: { typecheck: "bun ./check.ts" } }));
	await Bun.write(dir.join("check.ts"), 'import { appendFileSync } from "node:fs"; appendFileSync("runs.log", "+");');
	await Bun.write(dir.join("source.ts"), "export const value = 1;");
	await Bun.write(
		dir.join("source.test.ts"),
		`import { test, expect } from "bun:test";
import { value } from "./source";
test("positive", () => expect(value).toBeGreaterThan(0));`,
	);
}

describe("verify", () => {
	it("plans only the changed source's consumers and owning project, then refreshes after an import edit", async () => {
		await using dir = await TempDir.create("verify-plan-");
		const cwd = dir.path();
		await Bun.write(path.join(cwd, "package.json"), JSON.stringify({ scripts: { check: "bun run all" } }));
		await Bun.write(path.join(cwd, "pkg/package.json"), JSON.stringify({ scripts: { typecheck: "tsc --noEmit" } }));
		await Bun.write(path.join(cwd, "pkg/source.ts"), "export const value = 1;\n");
		await Bun.write(path.join(cwd, "pkg/other.ts"), "export const value = 2;\n");
		await Bun.write(path.join(cwd, "pkg/barrel.ts"), 'export { value } from "./source";\n');
		await Bun.write(path.join(cwd, "pkg/reads value.test.ts"), 'import { value } from "./barrel";\n');
		await Bun.write(path.join(cwd, "pkg/other.test.ts"), 'import { value } from "./other";\n');
		const tool = new VerifyTool(sessionFor(cwd));
		const params = { paths: ["pkg/source.ts"], plan: true };
		const first = await tool.execute("plan", params);
		const plan = first.content.find(block => block.type === "text")?.text ?? "";
		expect(plan).toContain("bun test './reads value.test.ts'");
		expect(plan).toContain("[pkg] bun run typecheck");
		expect(plan).not.toContain("other.test.ts");
		expect(plan).not.toContain("run check");

		await Bun.write(path.join(cwd, "pkg/barrel.ts"), 'export { value } from "./other";\n');
		const next = await tool.execute("refresh", params);
		const updated = next.content.find(block => block.type === "text")?.text ?? "";
		expect(updated).not.toContain("reads value.test.ts");
		expect(updated).toContain("No affected tests");
	});

	it("gates only affected packages and reports uncovered sources even when another test is selected", async () => {
		await using dir = await TempDir.create("verify-scoped-gate-");
		await Bun.write(dir.join("package.json"), JSON.stringify({ scripts: { check: "bun run --workspaces check" } }));
		await Bun.write(
			dir.join("pkg/package.json"),
			JSON.stringify({
				scripts: {
					typecheck: "bun check --no-script -p tsconfig.json",
					fmt: "oxfmt --write .",
					lint: "oxlint --fix .",
				},
			}),
		);
		await Bun.write(dir.join("pkg/tsconfig.json"), "{}");
		await Bun.write(dir.join("pkg/used.ts"), "export const used = true;");
		await Bun.write(dir.join("pkg/untested.ts"), "export const untested = true;");
		await Bun.write(dir.join("pkg/used.test.ts"), 'import { used } from "./used";');
		await Bun.write(dir.join("pkg/other.test.ts"), "export {};");
		const tool = new VerifyTool(sessionFor(dir.path()));
		const result = await tool.execute("scope", { gate: true, plan: true, paths: ["pkg/used.ts", "pkg/untested.ts"] });
		const plan = result.content.find(block => block.type === "text")?.text ?? "";
		expect(plan).toContain("MISSING GATES");
		expect(plan).toContain("No affected tests for pkg/untested.ts");
		expect(plan).not.toContain("No affected tests for pkg/used.ts");
		expect(plan).toContain("types [pkg] bun check --no-script -p tsconfig.json");
		expect(plan).toContain("test [pkg] bun test --no-install ./used.test.ts");
		expect(plan).not.toMatch(/other\.test|--workspaces|--write|--fix/);
	});

	it("reports unavailable Python and Rust gates without querying the host during offline previews", async () => {
		await using dir = await TempDir.create("verify-offline-");
		await Bun.write(dir.join("py/pyproject.toml"), "[tool.ruff]\n");
		await Bun.write(dir.join("py/source.py"), "value = 1\n");
		await Bun.write(dir.join("rs/Cargo.toml"), '[package]\nname = "core-lib"\nversion = "1.0.0"\n');
		await Bun.write(dir.join("rs/src/lib.rs"), "pub fn f() {}\n");
		const tool = new VerifyTool(sessionFor(dir.path()), { offlinePlan: true });
		for (const [target, project] of [
			["py/source.py", "Python [py]"],
			["rs/src/lib.rs", "Rust [rs]"],
		] as const) {
			const result = await tool.execute(target, { gate: true, target, plan: true });
			const plan = result.content.find(block => block.type === "text")?.text ?? "";
			for (const kind of ["format", "lint", "types"]) expect(plan).toContain(`${project} missing ${kind}`);
			expect(plan).toContain("MISSING GATES");
			expect(plan).toContain("No checks selected");
		}
		await expect(tool.execute("implicit", { plan: true })).rejects.toThrow("Offline planning requires");
		await expect(tool.execute("execute", { paths: ["py/source.py"] })).rejects.toThrow("plan:true");
	});

	it("never accepts missing gate coverage as a baseline or substitutes explicit commands", async () => {
		await using dir = await TempDir.create("verify-missing-");
		const tool = new VerifyTool(sessionFor(dir.path()));
		const result = await tool.execute("missing", { gate: true, paths: ["deleted.ts"], baseline: true });
		const report = result.content.find(block => block.type === "text")?.text ?? "";
		expect(result.isError).toBe(true);
		expect(report).toContain("MISSING GATES");
		expect(report).not.toContain("Baseline recorded");
		await expect(tool.execute("override", { gate: true, commands: ["true"] })).rejects.toThrow("not both");
	});

	it("merges shared failures across checks without losing distinct sites or resolved evidence", async () => {
		await using dir = await TempDir.create("verify-shared-failures-");
		const session = sessionFor(dir.path());
		const messages: Message[] = [];
		session.getContextMessages = () => messages;
		const bash = (await BUILTIN_TOOLS.bash(session)) ?? undefined;
		session.getToolForEvalBridge = name => (name === "bash" ? bash : undefined);
		const tool = new VerifyTool(session);
		const shared = "code.ts(2,1): error TS1001: same issue\n";
		await Bun.write(dir.join("build.log"), `${shared}code.ts(4,1): error TS1001: same issue\n`);
		await Bun.write(dir.join("lint.log"), shared);
		const params = { commands: ["cat build.log; false", "cat lint.log; false"] };
		const before = await tool.execute("shared", { ...params, baseline: true });
		const report = before.content.find(block => block.type === "text")?.text ?? "";
		expect(report.match(/same issue/g)).toHaveLength(2);
		expect(report).toContain("#1,#2 code.ts:2:1");
		expect(report).toContain("#1 code.ts:4:1");
		messages.push({
			role: "toolResult",
			toolName: "verify",
			toolCallId: "shared",
			content: before.content,
			isError: true,
			timestamp: Date.now(),
		});
		await Bun.write(dir.join("build.log"), "code.ts(5,1): error TS1002: different issue\n");
		await Bun.write(dir.join("lint.log"), "code.ts(5,1): error TS1002: different issue\n");
		const after = await tool.execute("fixed", params);
		const delta = after.content.find(block => block.type === "text")?.text ?? "";
		expect(delta).toContain("1 new, 0 recurring, 2 resolved");
		expect(delta).toContain("new #1,#2 code.ts:5:1");
		expect(delta).toContain("resolved #1,#2 code.ts:2:1");
	});

	it("scopes the repository Rust runner and compiler check to the changed crate", async () => {
		await using dir = await TempDir.create("verify-cargo-");
		const cwd = dir.path();
		await Bun.write(path.join(cwd, "package.json"), JSON.stringify({ scripts: { "test:rs": "bun test-rs.ts" } }));
		await Bun.write(path.join(cwd, "crate/Cargo.toml"), '[package]\nname = "core-lib"\nversion = "1.0.0"\n');
		await Bun.write(path.join(cwd, "crate/src/lib.rs"), "pub fn f() {}\n");
		const tool = new VerifyTool(sessionFor(cwd));
		const result = await tool.execute("cargo", { target: "crate/src/lib.rs", plan: true });
		const plan = result.content.find(block => block.type === "text")?.text ?? "";
		expect(plan).toContain("bun run test:rs -- --package core-lib");
		expect(plan).toContain("[crate] cargo check");
		expect(plan).not.toContain("cargo test");
	});

	it("refuses execution without the authorized bash bridge, even with a registry hit", async () => {
		await using dir = await TempDir.create("verify-gate-");
		const session = sessionFor(dir.path());
		const bash = (await BUILTIN_TOOLS.bash(session)) ?? undefined;
		session.getToolByName = name => (name === "bash" ? bash : undefined);
		const tool = new VerifyTool(session);
		const params = { commands: ["printf forbidden"] };
		await expect(tool.execute("disabled", params)).rejects.toThrow("requires bash enabled");
		session.getPlanModeState = () => ({ enabled: true, planFilePath: "local://plan.md" });
		await expect(tool.execute("plan-only", params)).rejects.toThrow("plan:true");
	});

	it("never establishes a baseline from an empty test run or changes made during execution", async () => {
		await using dir = await TempDir.create("verify-incomplete-");
		const session = sessionFor(dir.path());
		const bash = (await BUILTIN_TOOLS.bash(session)) ?? undefined;
		session.getToolForEvalBridge = name => (name === "bash" ? bash : undefined);
		const tool = new VerifyTool(session);
		const empty = await tool.execute("empty", { commands: ["printf 'No tests found'"], baseline: true });
		expect(empty.isError).toBe(true);
		expect(empty.content.find(block => block.type === "text")?.text).toContain("no tests ran");
		const stale = await tool.execute("stale", {
			commands: ["printf 'export const a = 1;' > changed.ts"],
			baseline: true,
		});
		expect(stale.isError).toBe(true);
		const report = stale.content.find(block => block.type === "text")?.text;
		expect(report).toContain("STALE");
		expect(report).not.toContain("Baseline recorded");
	});

	it("distinguishes moved, added and fixed compiler failures only while the baseline is visible", async () => {
		await using dir = await TempDir.create("verify-baseline-");
		const session = sessionFor(dir.path());
		const messages: Message[] = [];
		session.getContextMessages = () => messages;
		const bash = (await BUILTIN_TOOLS.bash(session)) ?? undefined;
		session.getToolForEvalBridge = name => (name === "bash" ? bash : undefined);
		const tool = new VerifyTool(session);
		await Bun.write(
			path.join(dir.path(), "check.sh"),
			`if [[ -f edited.ts ]]; then
	printf '%s\\n' 'code.ts(8,1): error TS1001: recurring issue' 'code.ts(9,1): error TS1002: added issue'
else
	printf '%s\\n' 'code.ts(2,1): error TS1001: recurring issue' 'code.ts(3,1): error TS1003: fixed issue'
fi
false
`,
		);
		const params = { commands: ["source ./check.sh"] };
		const before = await tool.execute("before", { ...params, baseline: true });
		messages.push({
			role: "toolResult",
			toolName: "verify",
			toolCallId: "before",
			content: before.content,
			isError: before.isError === true,
			timestamp: Date.now(),
		});
		await Bun.write(path.join(dir.path(), "edited.ts"), "export const edited = true;\n");
		const after = await tool.execute("after", params);
		const report = after.content.find(block => block.type === "text")?.text ?? "";
		expect(report).toContain("1 new, 1 recurring, 1 resolved");
		expect(report).not.toContain("recurring issue");
		expect(report).toMatch(/^new .*TS1002.*added issue/m);
		expect(report).toMatch(/^resolved .*TS1003.*fixed issue/m);
		messages.length = 0;
		const compacted = await tool.execute("compacted", params);
		expect(compacted.content.find(block => block.type === "text")?.text).toContain("No visible matching baseline");
	});

	it("keeps raw failure sites visible beside a replayable digest and refuses a clipped baseline", async () => {
		await using dir = await TempDir.create("verify-digest-");
		await using storage = await TempDir.create("verify-artifacts-");
		const { tool, session } = await participant(dir, new ArtifactManager(storage.absolute()), "Checker");
		const repeated = "code.ts(1,1): error TS1001: repeated failure\n".repeat(100);
		const distinct = "code.ts(17,1): error TS1002: distinct failure\n";
		const params = { commands: ["cat errors.log; false"], baseline: true };
		await Bun.write(dir.join("errors.log"), repeated + distinct);
		const report = text(await tool.execute("inline", params));
		expect(report).toContain("#1 code.ts:17:1 TS1002 distinct failure");
		expect(report).toContain("Baseline recorded.");
		const source = report.match(/#1 digest \(raw: (artifact:\/\/\d+)\)/)![1];
		expect(await readDigestArtifact(session, source)).toContain(repeated + distinct);

		const large = repeated.repeat(20) + distinct;
		await Bun.write(dir.join("errors.log"), large);
		const clipped = text(await tool.execute("spill", params));
		expect(clipped).toContain("output shortened");
		expect(clipped).not.toContain("Baseline recorded.");
		const spill = clipped.match(/#1 digest \(raw: (artifact:\/\/\d+)\)/)![1];
		expect(await readDigestArtifact(session, spill)).toContain(large);
	});

	it("reuses only an authorized matching pass by request and invalidates it after input edits", async () => {
		await using dir = await TempDir.create("verify-reuse-");
		await project(dir);
		await using storage = await TempDir.create("verify-artifacts-");
		const artifacts = new ArtifactManager(storage.absolute());
		const first = await participant(dir, artifacts, "First");
		const params = { paths: ["source.ts"] };
		const initial = await first.tool.execute("initial", { ...params, baseline: true });
		expect(text(initial)).toContain("Baseline recorded.");
		const second = await participant(dir, artifacts, "Second");
		const plan = { ...params, plan: true };
		expect(text(await second.tool.execute("prior", plan))).toContain("Historical verification: First passed");
		const other = await second.tool.execute("other", { paths: ["source.test.ts"], plan: true });
		expect(text(other)).not.toContain("Historical verification");
		const reuse = { ...params, reuse: true };
		expect(text(await second.tool.execute("reuse", reuse))).toContain("Reused by request; nothing ran");
		expect(await Bun.file(dir.join("runs.log")).text()).toBe("+");

		const restricted = await participant(dir, artifacts, "Restricted", "deny");
		expect(text(await restricted.tool.execute("denied", plan))).not.toContain("Historical verification");
		delete restricted.session.getToolForEvalBridge;
		await expect(restricted.tool.execute("disabled", reuse)).rejects.toThrow("requires bash enabled");

		const fresh = text(await second.tool.execute("fresh", params));
		expect(fresh).toContain("No visible matching baseline");
		expect(fresh).not.toContain("Reused");
		expect(await Bun.file(dir.join("runs.log")).text()).toBe("++");
		await Bun.write(dir.join("source.ts"), "export const value = 2;");
		expect(text(await second.tool.execute("stale", plan))).not.toContain("Historical verification");
		expect(text(await second.tool.execute("changed", reuse))).not.toContain("Reused");
		await Bun.write(dir.join("package-lock.json"), "{}");
		expect(text(await second.tool.execute("lock", reuse))).not.toContain("Reused");
		expect(await Bun.file(dir.join("runs.log")).text()).toBe("++++");
	});

	it("shares failure fingerprints, never command output or another agent's baseline", async () => {
		await using dir = await TempDir.create("verify-evidence-");
		await project(dir);
		await Bun.write(
			dir.join("check.ts"),
			'console.log("source.ts(1,1): error TS1001: private-message"); process.exit(1);',
		);
		await using storage = await TempDir.create("verify-artifacts-");
		const { tool, session } = await participant(dir, new ArtifactManager(storage.absolute()), "Author");
		const params = { paths: ["source.ts"] };
		const first = await tool.execute("author", { ...params, baseline: true });
		const report = text(first);
		expect(report).toContain("private-message");
		const revision = report.match(/@([a-f0-9]{64})/)![1];
		const prior = await readVerification(session, revision);
		expect(prior).toMatchObject({ revision, paths: params.paths, agent: "Author", passed: false });
		expect(prior?.selection).toMatch(/^[a-f0-9]{64}$/);
		expect(prior?.diagnostics.some(line => line.includes("TS1001 sha256:"))).toBe(true);
		expect(JSON.stringify(prior)).not.toMatch(/private-message|bun run/);
		const messages: Message[] = [
			{
				role: "toolResult",
				toolName: "verify",
				toolCallId: "author",
				content: first.content,
				isError: true,
				timestamp: Date.now(),
			},
		];
		session.getContextMessages = () => messages;
		session.getAgentId = () => "Reader";
		const preview = text(await tool.execute("plan", { ...params, plan: true }));
		expect(preview).toContain("Historical verification: Author failed");
		expect(preview).not.toContain("private-message");
		const rerun = await tool.execute("reader", { ...params, reuse: true });
		expect(rerun.isError).toBe(true);
		expect(text(rerun)).toContain("No visible matching baseline");
	});

	it("never caches explicit commands or reports a gap as a passing check", async () => {
		await using dir = await TempDir.create("verify-unbound-");
		await using storage = await TempDir.create("verify-artifacts-");
		const { tool, session } = await participant(dir, new ArtifactManager(storage.absolute()), "Caller");
		await Bun.write(
			dir.join("only.test.ts"),
			'import { expect, test } from "bun:test"; test("ok", () => expect(1 + 1).toBe(2));',
		);
		const paths = ["only.test.ts"];
		const manual = { paths, commands: ["printf done >> manual.log"], reuse: true };
		await tool.execute("one", manual);
		await tool.execute("two", manual);
		expect(await Bun.file(dir.join("manual.log")).text()).toBe("donedone");
		const partial = await tool.execute("partial", { paths, baseline: true });
		expect(partial.isError).toBe(true);
		expect(text(partial)).toContain("No project check discovered");
		expect(text(partial)).not.toContain("Baseline recorded.");
		const revision = text(partial).match(/@([a-f0-9]{64})/)![1];
		expect(await readVerification(session, revision)).toBeUndefined();
	});
});
