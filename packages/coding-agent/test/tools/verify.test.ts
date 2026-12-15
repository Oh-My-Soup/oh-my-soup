import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import type { Message } from "@oh-my-soup/pi-ai";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { BUILTIN_TOOLS, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { VerifyTool } from "@oh-my-soup/pi-coding-agent/tools/insight/verify";
import { TempDir } from "@oh-my-soup/pi-utils";

function sessionFor(cwd: string): ToolSession {
	return {
		cwd,
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		settings: Settings.isolated({ "bash.autoBackground.enabled": false }),
	};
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
});
