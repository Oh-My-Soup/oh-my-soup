import { expect, it } from "bun:test";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { EditTool } from "@oh-my-soup/pi-coding-agent/edit";
import { getEditStore } from "@oh-my-soup/pi-coding-agent/edit/store";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { SliceTool } from "@oh-my-soup/pi-coding-agent/tools/insight/slice";
import { countTokens } from "@oh-my-soup/pi-natives";
import { TempDir } from "@oh-my-soup/pi-utils";

function session(cwd: string): ToolSession {
	return {
		cwd,
		hasUI: false,
		enableLsp: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		settings: Settings.isolated(),
	};
}

function text(result: AgentToolResult): string {
	return result.content
		.filter(block => block.type === "text")
		.map(block => block.text)
		.join("\n");
}

it("fits even the omission notice into a tiny budget without exposing a partial line or an unused tag", async () => {
	await using temp = await TempDir.create("@oms-slice-tiny-");
	const file = temp.join("a.ts");
	await Bun.write(file, `export const value = '${"long text ".repeat(100)}';\n`);
	const context = session(temp.path());
	const tool = new SliceTool(context);
	const limited = text(await tool.execute("limited", { target: "a.ts", include: [], budget: 12 }));
	expect(countTokens(limited)).toBeLessThanOrEqual(12);
	expect(limited).toContain("read a.ts:1-1");
	expect(limited).not.toContain("1:export");
	const tiny = text(await tool.execute("tiny", { target: "a.ts", include: [], budget: 1 }));
	expect(countTokens(tiny)).toBe(1);
	expect(getEditStore(context).headHash(file)).toBeNull();
});

it("anchors a cropped implementation to the whole file and authorizes only emitted source lines", async () => {
	await using temp = await TempDir.create("@oms-slice-edit-");
	const file = temp.join("lib.ts");
	const source = `const extra = 1;\nexport function title() {\n\treturn '${"title text ".repeat(100)}';\n}\n`;
	await Bun.write(file, source.replaceAll("\n", "\r\n"));
	const context = session(temp.path());
	const output = text(await new SliceTool(context).execute("slice", { target: "title", include: [], budget: 64 }));
	expect(countTokens(output)).toBeLessThanOrEqual(64);
	const [header, signature] = output.split("\n");
	expect(header).toMatch(/^\[lib\.ts#[0-9A-F]{4}\]$/);
	expect(signature).toBe("2:export function title() {");
	expect(output).not.toContain("3:\treturn");
	expect(output).toContain("read lib.ts:3-4");
	const tag = header.slice(-5, -1);
	const store = getEditStore(context);
	expect(store.byHashText(file, tag)).toBe(source);
	expect(store.seenLines(file, tag)).toEqual([2]);
	await new EditTool(context, "hashline").execute("edit", {
		input: `${header}\nPUT 2.=2:\n+export function heading() {\n`,
	});
	expect((await Bun.file(file).text()).replaceAll("\r\n", "\n")).toBe(source.replace("title()", "heading()"));
});

it("condenses only unchanged, visible dependencies and honors fresh without hiding types or constants", async () => {
	await using temp = await TempDir.create("@oms-slice-visible-");
	const file = temp.join("math.ts");
	const source = [
		"type Input = { value: number };",
		"const STEP = 3;",
		"function scale(n: number) {",
		"\treturn n * 2;",
		"}",
		"export function compute(x: Input) {",
		"\treturn scale(x.value) + STEP;",
		"}",
	].join("\n");
	await Bun.write(file, source);
	const context = session(temp.path());
	const tool = new SliceTool(context);
	const run = (fresh = false) =>
		tool.execute("slice", { target: "compute", include: ["dependencies", "types", "constants"], fresh });
	const first = await run();
	expect(text(first)).toContain("1:type Input = { value: number };");
	expect(text(first)).toContain("2:const STEP = 3;");
	expect(text(first)).toContain("4:\treturn n * 2;");
	context.getContextMessages = () => [
		{
			role: "toolResult",
			toolCallId: "slice",
			toolName: "slice",
			content: first.content,
			timestamp: 1,
			isError: false,
		},
	];
	const visible = text(await run());
	expect(visible).toContain("3:function scale(n: number) {");
	expect(visible).toContain("math.ts:3-5");
	expect(visible).not.toContain("return n * 2;");
	expect(text(await run(true))).toContain("4:\treturn n * 2;");
	await Bun.write(file, source.replace("n * 2", "n * 111"));
	expect(text(await run())).toContain("4:\treturn n * 111;");
});

it("marks fallback caller evidence and emits a shared source line only once", async () => {
	await using temp = await TempDir.create("@oms-slice-callers-");
	await Bun.write(temp.join("f.ts"), "export function inc(n: number) { return n + 1; }\n");
	await Bun.write(temp.join("use.ts"), 'import { inc } from "./f";\nexport const answer = inc(inc(40));\n');
	const tool = new SliceTool(session(temp.path()));
	const output = text(await tool.execute("slice", { target: "inc", file: "f.ts", include: ["callers"] }));
	expect(output).toContain("inferred");
	expect(output).toMatch(/\[use\.ts#[0-9A-F]{4}\]/);
	expect(output.match(/^2:export const answer = inc\(inc\(40\)\);$/gm)).toHaveLength(1);
});

it("keeps selected ranges, aliased types and filtered callers editable ahead of an oversized body", async () => {
	await using temp = await TempDir.create("@oms-inspect-");
	const core = temp.join("core.ts");
	const consumer = temp.join("use.ts");
	await Bun.write(temp.join("model.ts"), "export interface Price { amount: number }\n");
	await Bun.write(
		core,
		[
			'import type { Price as Input } from "./model";',
			"export function quote(item: Input) {",
			`\tconst description = '${"too large ".repeat(500)}';`,
			"\treturn item.amount;",
			"}",
		].join("\n"),
	);
	await Bun.write(temp.join("a.ts"), `import { quote } from "./core";\n${"quote({ amount: 0 });\n".repeat(140)}`);
	await Bun.write(
		consumer,
		'import { quote as cost } from "./core";\nconst item = { amount: 42 };\nconst total = cost(item);\nexport { total };\n',
	);
	const context = session(temp.path());
	const output = text(
		await new SliceTool(context).execute("inspect", {
			target: "quote",
			inspect: true,
			ranges: ["use.ts:2-3", "./use.ts:3-4", "core.ts:4-4"],
			callers: ["./use.ts"],
			budget: 260,
		}),
	);
	expect(countTokens(output)).toBeLessThanOrEqual(260);
	expect(output).toContain("signature (structural)");
	expect(output).toContain("2:export function quote(item: Input) {");
	expect(output).toContain("1:export interface Price { amount: number }");
	expect(output).toContain("caller? (inferred)");
	expect(output.match(/^3:const total = cost\(item\);$/gm)).toHaveLength(1);
	expect(output).toContain("4:export { total };");
	expect(output).not.toContain("[a.ts#");
	expect(output).not.toContain("too large");
	expect(output).toContain("4:\treturn item.amount;");
	expect(output).toContain("read core.ts:3-");
	const store = getEditStore(context);
	expect(store.seenLines(core, store.headHash(core)!)).toEqual([2, 4]);
	expect(store.seenLines(consumer, store.headHash(consumer)!)).toEqual([2, 3, 4]);
});

it("reports missing inspection evidence and rejects invalid or unavailable source ranges", async () => {
	await using temp = await TempDir.create("@oms-inspect-selection-");
	await Bun.write(temp.join("lib.ts"), "export const value = 1;\n");
	await Bun.write(temp.join("other.ts"), "export const unrelated = 2;\n");
	const tool = new SliceTool(session(temp.path()));
	const output = text(await tool.execute("inspect", { target: "value", inspect: true, callers: ["other.ts"] }));
	expect(output).toContain("no caller evidence in other.ts");
	expect(output).toContain("no related type declarations resolved");
	expect(output).not.toContain("unrelated");
	for (const range of ["lib.ts:1", "lib.ts:0-1", "lib.ts:2-1", "lib.ts:1-2", "../missing.ts:1-1"]) {
		await expect(tool.execute("invalid", { target: "value", inspect: true, ranges: [range] })).rejects.toThrow(
			/Invalid range|File not found in source graph/,
		);
	}
});
