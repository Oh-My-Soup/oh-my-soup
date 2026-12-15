import { describe, expect, it } from "bun:test";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { countTokens } from "@oh-my-soup/pi-natives";
import { TempDir } from "@oh-my-soup/pi-utils";
import { ImpactTool } from "../../src/tools/insight/impact";

function toolFor(dir: TempDir): ImpactTool {
	return new ImpactTool({
		cwd: dir.path(),
		enableLsp: false,
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		settings: Settings.isolated(),
	});
}

function textOf(result: AgentToolResult): string {
	return result.content.flatMap(block => (block.type === "text" ? [block.text] : [])).join("\n");
}

describe("impact", () => {
	it("distinguishes inferred references from transitive consumers and cuts the chain at the requested hop", async () => {
		await using dir = await TempDir.create("@oms-impact-");
		await Bun.write(dir.join("key.ts"), 'export function makeKey() { return "entry"; }\n');
		await Bun.write(dir.join("index.ts"), 'export { makeKey } from "./key";\n');
		await Bun.write(
			dir.join("rpc.ts"),
			'import { makeKey } from "./index";\nexport function query() { return localStorage.getItem(makeKey()); }\n',
		);
		await Bun.write(dir.join("query.test.ts"), 'import { query } from "./rpc";\nquery();\n');
		const tool = toolFor(dir);
		const full = textOf(await tool.execute("chain", { target: "makeKey", depth: 3 }));
		expect(full).toMatch(/1 direct.*2 transitive.*affected tests: 1/);
		expect(full).toMatch(/direct index\.ts:1 .*public API\/barrel/);
		expect(full).toMatch(/transitive 2 rpc\.ts:1 .*index\.ts.*RPC/);
		expect(full).toMatch(/:2 .*persistence.*localStorage\.getItem/);
		expect(full).toMatch(/transitive 3 test query\.test\.ts:1 .*rpc\.ts/);
		expect(full).toContain("ref inferred");
		expect(full).not.toContain("ref lsp");
		expect(full).toMatch(/Partial: .*lsp/i);
		expect(full.match(/export \{ makeKey \}/g)).toHaveLength(1);

		const shallow = textOf(await tool.execute("direct", { target: "makeKey", depth: 1 }));
		expect(shallow).toContain("direct index.ts:1");
		expect(shallow).toMatch(/0 transitive.*affected tests: 0/);
		expect(shallow).not.toContain("rpc.ts");
		expect(shallow).not.toContain("query.test.ts");
		expect(shallow).toMatch(/Partial: .*depth/);
	});

	it("rejects ambiguous declarations and scopes the impact to the selected file", async () => {
		await using dir = await TempDir.create("@oms-impact-");
		await Bun.write(dir.join("left.ts"), "export function load() { return 1; }\n");
		await Bun.write(dir.join("right.ts"), "export function load() { return 2; }\n");
		await Bun.write(dir.join("caller.ts"), 'import { load } from "./left";\nload();\n');
		const tool = toolFor(dir);
		await expect(tool.execute("ambiguous", { target: "load" })).rejects.toThrow(/ambiguous.*load/is);
		const scoped = textOf(await tool.execute("scoped", { target: "load", file: "right.ts", line: 1 }));
		expect(scoped).toContain("target right.ts:1");
		expect(scoped).not.toContain("caller.ts");
	});

	it("counts all consumers of a file but marks evidence omitted by the token budget", async () => {
		await using dir = await TempDir.create("@oms-impact-");
		await Bun.write(dir.join("values.ts"), "export const amount = 42;\n");
		for (let i = 0; i < 10; i++) {
			await Bun.write(dir.join(`use-${i}.ts`), 'import { amount } from "./values";\nexport const value = amount;\n');
		}
		const budget = 96;
		const text = textOf(await toolFor(dir).execute("bounded", { target: "values.ts", budget }));
		expect(countTokens(text)).toBeLessThanOrEqual(budget);
		expect(text).toContain("10 direct");
		expect(text).toContain("Partial: token budget");
	});
});
