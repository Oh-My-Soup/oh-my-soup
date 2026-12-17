import { describe, expect, it } from "bun:test";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { ArtifactManager } from "@oh-my-soup/pi-coding-agent/session/artifacts";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { ProbeTool } from "@oh-my-soup/pi-coding-agent/tools/insight/probe";
import { dispatchXdevTool } from "@oh-my-soup/pi-coding-agent/tools/xdev";
import { countTokens } from "@oh-my-soup/pi-natives";
import { parseSpillUrl, TempDir } from "@oh-my-soup/pi-utils";
import { computeFileHash } from "@oh-my-soup/pi-coding-agent/tools/hashline-format";

function setup(dir: TempDir, enabled = ["context", "slice", "impact", "contract", "verify"]) {
	const artifacts = new ArtifactManager(dir.join("artifacts"), null);
	const session: ToolSession = {
		cwd: dir.absolute(),
		hasUI: false,
		settings: Settings.isolated(),
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		getEnabledToolNames: () => enabled,
		allocateOutputArtifact: () => artifacts.allocatePath(),
	};
	const tool = new ProbeTool(session);
	return { tool, session, artifacts };
}

function text(result: AgentToolResult): string {
	return result.content.find(block => block.type === "text")!.text;
}

describe("probe", () => {
	it("replays mounted context across edits, compaction and reset without leaking fixture rows", async () => {
		await using dir = await TempDir.create("@probe-parent-");
		const { tool, artifacts } = setup(dir);
		const source = "fixture-only\nold\n";
		const initial = `[src/a.ts#${computeFileHash(source)}]\n1:fixture-only\n2:old`;
		const args = { path: "src/a.ts" };
		const { result } = await dispatchXdevTool(
			{
				tools: new Map([[tool.name, tool]]),
				mountedNames: new Set([tool.name]),
				builtInNames: new Set([tool.name]),
				isActive: () => false,
			},
			tool.name,
			JSON.stringify({
				files: { "src/a.ts": source },
				steps: [
					{ tool: "xd://context", args, expect: { contains: initial, maxTokens: countTokens(initial) } },
					{ edit: args.path, content: "fixture-only\nnew\n" },
					{ tool: "context", args, expect: { contains: "2:new", absent: "fixture-only" } },
					{ compact: true },
					{ tool: "context", args, expect: { contains: ["1:fixture-only", "2:new"] } },
					{ reset: true },
					{ tool: "context", args, expect: { contains: "1:fixture-only" } },
				],
			}),
			"probe",
		);
		expect(result.isError).not.toBe(true);
		const report = text(result);
		expect(report).toContain(`${countTokens(initial)}t`);
		expect(report).not.toContain("fixture-only");
		const id = parseSpillUrl(report.match(/local:\/\/\d+\.log/)![0])!;
		const raw = await Bun.file((await artifacts.getPath(String(id)))!).text();
		expect(raw).toContain(initial);
		expect(raw).toContain("Changed since #");
		expect(await Bun.file(dir.join(args.path)).exists()).toBe(false);
	});

	it("distinguishes expected device validation errors from failed assertions and keeps replaying", async () => {
		await using dir = await TempDir.create("@probe-assert-");
		const { tool } = setup(dir);
		const result = await tool.execute("probe", {
			files: { "a.ts": "private-row" },
			steps: [
				{ tool: "context", args: {}, expect: { error: true, contains: "Invalid args for xd://context" } },
				{
					tool: "context",
					args: { path: "a.ts" },
					expect: { contains: "miss", absent: "private-row", maxTokens: 1 },
				},
				{ tool: "context", args: { path: "a.ts" }, expect: { error: true } },
			],
		});
		expect(result.isError).toBe(true);
		const report = text(result);
		expect(report).toContain("contains[0], absent[0], over 1t");
		expect(report).toContain("2 failed");
		expect(report).not.toContain("private-row");
	});

	it("uses fixture sources for analysis, contracts and plan-only verification", async () => {
		await using dir = await TempDir.create("@probe-reads-");
		const { tool } = setup(dir);
		const result = await tool.execute("probe", {
			files: {
				"a.ts": "export function parse(input: string): number { return input.length; }\n",
				"a.test.ts": 'import { parse } from "./a";\nparse("abc");\n',
			},
			steps: [
				{ tool: "slice", args: { target: "parse" }, expect: { contains: "input.length" } },
				{ tool: "impact", args: { target: "parse" }, expect: { contains: "a.test.ts" } },
				{ tool: "contract", args: { path: "a.ts", symbols: ["parse"] }, expect: { contains: "parse" } },
				{ tool: "verify", args: { paths: ["a.ts"] }, expect: { contains: ["plan @", "a.test.ts"] } },
				{ tool: "verify", args: { plan: false, commands: ["echo denied"] }, expect: { error: true } },
				{ tool: "contract", args: { path: "a.ts", implementation: "forbidden" }, expect: { error: true } },
			],
		});
		expect(text(result)).toContain("0 failed");
	});

	it("rejects disabled or replaced tools, recursion, host paths and internal URLs", async () => {
		await using dir = await TempDir.create("@probe-restrict-");
		const { session, tool } = setup(dir, ["context", "slice", "contract", "bash", "probe"]);
		session.getToolSources = () => ({
			context: "builtin\0context",
			contract: "builtin\0contract",
			slice: "custom\0slice",
			impact: "builtin\0impact",
		});
		await Bun.write(dir.join("a.ts"), "host-only");
		const result = await tool.execute("probe", {
			files: { "a.ts": "export const a = 1;" },
			steps: [
				{ tool: "context", args: { path: "a.ts" }, expect: { contains: "const a", absent: "host-only" } },
				{ tool: "slice", args: { target: "a.ts" }, expect: { error: true } },
				{ tool: "impact", args: { target: "a.ts" }, expect: { error: true } },
				{ tool: "probe", args: {}, expect: { error: true } },
				{ tool: "bash", args: { command: "echo denied" }, expect: { error: true } },
				{ tool: "contract", args: { path: "local://other.ts" }, expect: { error: true } },
				{ tool: "context", args: { path: dir.join("a.ts") }, expect: { error: true } },
			],
		});
		expect(text(result)).toContain("0 failed");
		for (const edit of [
			"../outside",
			"nested/.GIT/config",
			"C:stream",
			"\\\\server\\share",
			"local://x",
			"con.txt",
		]) {
			await expect(tool.execute("probe", { steps: [{ edit, content: "invalid" }] })).rejects.toThrow("fixture path");
		}
		session.getPlanModeState = () => ({ enabled: true, planFilePath: "local://plan.md" });
		await expect(tool.execute("probe", { steps: [{ reset: true }] })).rejects.toThrow("plan mode");
	});
});
