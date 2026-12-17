import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { TempDir } from "@oh-my-soup/pi-utils";
import { Draft, type DraftChange } from "../../src/commit/selective/draft";
import { ChangeJournal, readInspectionFile } from "../../src/commit/selective/journal";
import { changedSymbols } from "../../src/tools/insight/change-symbols";

function change(head: string | null, work: string | null, path = "src/example.ts"): DraftChange {
	return {
		path,
		head,
		work,
		headMode: head === null ? null : "100644",
		mode: work === null ? null : "100644",
		counts: { added: 0, removed: 0 },
		editors: [],
		records: [],
	};
}

describe("semantic change evidence", () => {
	it("attributes a same-line method edit to its owner, not the enclosing class or sibling methods", () => {
		const head = `export class First { run() { return 1; } stop() {} }
export class Second { run() { return 1; } }`;
		const work = `// shifted\n${head.replace("return 1;", 'return "private body";')}`;
		expect(changedSymbols(change(head, work))).toEqual(["~ function First.run src/example.ts:2"]);
	});

	it("keeps the correct side's line numbers through renames and changes to public types", () => {
		const head = `export interface Input { id: string }
export function oldName() {}
export type Result = string;
export function keep() { return 1; }`;
		const work = `export interface Input { id: number }

export type Result = number;
export const newName = () => 3;
export function keep() { return 2; }`;
		expect(changedSymbols(change(head, work))).toEqual([
			"~ type Input src/example.ts:1",
			"- function oldName src/example.ts:2",
			"~ type Result src/example.ts:3",
			"+ function newName src/example.ts:4",
			"~ function keep src/example.ts:5",
		]);
	});

	it("does not report moved declarations or line endings, but notices a changed overload", () => {
		const api = `function read(id: number): string;
function read(id: unknown) { return String(id); }`;
		const helper = "const other = 1;";
		expect(changedSymbols(change(`${api}\n${helper}`, `${helper}\r\n${api.replaceAll("\n", "\r\n")}`))).toEqual([]);
		expect(changedSymbols(change(api, api.replace("number", "bigint")))).toEqual([
			"~ function read src/example.ts:1",
		]);
	});

	it("reports only identifiers in a created or deleted file, including private methods", () => {
		const text = `class Job {
  #run() { return "hidden"; }
  "sensitive"() {}
}`;
		for (const sign of ["+", "-"]) {
			const file = sign === "+" ? change(null, text) : change(text, null);
			expect(changedSymbols(file)).toEqual([
				`${sign} class Job src/example.ts:1`,
				`${sign} function Job.#run src/example.ts:2`,
			]);
		}
	});

	it("finds nested Python and Rust method edits despite moved lines and matching sibling names", () => {
		const python = `class Worker:
    def run(self):
        return 1
class Other:
    def run(self): return 1`;
		const rust = `impl Worker {
    pub fn run(&self) -> usize {
        1
    }
}
impl Other {
    pub fn run(&self) -> usize { 1 }
}`;
		for (const [path, head] of [
			["worker.py", python],
			["lib.rs", rust],
		] as const) {
			const work = `\n${head.replace("1", "2")}`;
			expect(changedSymbols(change(head, work, path))).toEqual([`~ function Worker.run ${path}:3`]);
		}
	});

	it("does not mistake an unsafe, unparseable or oversized snapshot for a deletion", () => {
		const text = "export function keep() {}";
		for (const path of ["../out.ts", "secrets/token.ts", "notes\nother.ts", "example.txt"]) {
			expect(changedSymbols(change(null, text, path))).toEqual([]);
		}
		expect(changedSymbols(change(text, "export function ("))).toEqual([]);
		expect(changedSymbols(change(text, " ".repeat(1024 * 1024)))).toEqual([]);
	});
});

describe("read-only draft inspection", () => {
	it("borrows the same evidence without affecting selection", () => {
		const files = [{ ...change(null, "export const a = 1;"), selected: new Set<number>(), wholeSelected: false }];
		const draft = new Draft({
			root: ".",
			head: null,
			caller: "Main",
			scope: new Set(["Main"]),
			agents: [],
			files,
			staged: [],
			skipped: [],
			journaled: false,
		});
		expect(draft.inspect()).toBe(files);
		expect(changedSymbols(draft.inspect()[0]!)).toEqual(["+ constant a src/example.ts:1"]);
		expect(draft.selection()).toEqual([]);
	});

	it("rejects symlinked parents before reading the worktree or journal blobs", async () => {
		await using dir = await TempDir.create("oms-change-links-");
		await fs.mkdir(dir.join("repo"));
		await Bun.write(dir.join("external/out.ts"), "export const outside = true;");
		await fs.symlink(await fs.realpath(dir.join("external")), dir.join("repo/link"), "junction");
		const root = await fs.realpath(dir.join("repo"));
		expect(await readInspectionFile(root, "link/out.ts", 1024)).toBeUndefined();
		const journal = new ChangeJournal(dir.join("artifacts"));
		// A first write of an existing file stores its prior content as a base blob.
		journal.recordChange({ agent: "Main", tool: "edit", path: dir.join("repo/a.ts"), before: "old", after: "text" });
		const [record] = await journal.read(true);
		if (typeof record?.base !== "string") throw new Error("Expected a journaled base blob");
		expect((await journal.snapshots([record], true))?.[0]?.after).toBe("text");
		await fs.rename(dir.join("artifacts/blobs"), dir.join("detached"));
		await fs.symlink(await fs.realpath(dir.join("detached")), dir.join("artifacts/blobs"), "junction");
		expect(await journal.snapshots([record], true)).toBeUndefined();
		expect(await journal.snapshots([{ ...record, base: `../../detached/${record.base}` }], true)).toBeUndefined();
	});
});
