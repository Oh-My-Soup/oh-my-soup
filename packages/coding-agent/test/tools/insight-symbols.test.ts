import { describe, expect, it } from "bun:test";
import type { SourceFile, SourceGraph } from "../../src/tools/insight/graph";
import { declarationPosition, dependencies, resolveTarget } from "../../src/tools/insight/symbols";

function graph(sources: Record<string, [string, Record<string, string>?]>): SourceGraph {
	const files = new Map<string, SourceFile>();
	const consumers = new Map<string, string[]>();
	for (const [path, [text, edges]] of Object.entries(sources)) {
		const modules = new Map(Object.entries(edges ?? {}));
		const imports = Array.from(new Set(modules.values()));
		files.set(path, { path, text, imports, modules, test: false });
		for (const imported of imports) {
			const paths = consumers.get(imported) ?? [];
			paths.push(path);
			consumers.set(imported, paths);
		}
	}
	return { files, consumers, revision: "fixture", gaps: [] };
}

describe("insight declarations", () => {
	it("reports duplicate locations and honors file, method owner and interior line", () => {
		const sources = graph({
			"src/a.ts": ["export class A {\n  run() {\n    return '}';\n  }\n}\nclass B { run() {} }\n"],
			"src/b.js": ["export const run = () => 42;"],
		});
		expect(() => resolveTarget(sources, "run")).toThrow(
			/src\/a\.ts:2 A\.run[\s\S]*src\/a\.ts:6 B\.run[\s\S]*src\/b\.js:1/,
		);
		expect(resolveTarget(sources, "run", "src/b.js").kind).toBe("function");
		const method = resolveTarget(sources, "A.run");
		expect(method).toMatchObject({ start: 2, signatureEnd: 2, end: 4, kind: "function" });
		expect(declarationPosition(method)).toEqual({ line: 2, column: 3 });
		expect(resolveTarget(sources, "run", "./src/a.ts", 3).name).toBe("A.run");
		expect(resolveTarget(sources, "src/a.ts")).toMatchObject({ name: "", start: 1, end: 6 });
	});

	it("follows type, namespace and renamed exports through a cyclic barrel without collecting homonyms", () => {
		const sources = graph({
			"entry.ts": [
				`import type { Public as Input } from '@api';
import { twice as scale, unused } from '@api';
import * as api from '@api';
const factor = 2;
const noise = 'not a dependency';
export const run = (
  value: Input,
) => {
  const unused = value.noise;
  // noise, unused
  return scale(factor + api.LIMIT) + unused + 'noise';
};`,
				{ "@api": "index.ts" },
			],
			"index.ts": [
				"export type { Data as Public } from './impl'; export * from './other';",
				{ "./impl": "impl.ts", "./other": "other.ts" },
			],
			"other.ts": [
				"export * from './index'; export { double as twice, LIMIT, unused } from './impl';",
				{ "./index": "index.ts", "./impl": "impl.ts" },
			],
			"impl.ts": [
				"export interface Data { noise: number }\nexport const LIMIT = 2, unused = 0;\nexport function double(x: number) { return 2*x; }",
			],
			"other.js": ["export const LIMIT = 0; export function scale() {}"],
		});
		const decl = resolveTarget(sources, "run");
		expect(decl).toMatchObject({ kind: "function", start: 6, signatureEnd: 8, end: 12 });
		expect(
			dependencies(sources, decl)
				.map(d => `${d.file.path}:${d.kind}:${d.name}`)
				.sort(),
		).toEqual(["entry.ts:constant:factor", "impl.ts:constant:LIMIT", "impl.ts:function:double", "impl.ts:type:Data"]);
	});

	it("keeps an anonymous default import and a sibling method distinct from same-named locals", () => {
		const sources = graph({
			"main.js": [
				`import format from './format.js';
const transform = 0;
class Renderer {
  transform(value) { return value; }
  render(value) { return format(this.transform(value)); }
}`,
				{ "./format.js": "format.js" },
			],
			"format.js": ["export default value => String(value);"],
		});
		const decl = resolveTarget(sources, "Renderer.render");
		expect(
			dependencies(sources, decl)
				.map(d => `${d.file.path}:${d.name}`)
				.sort(),
		).toEqual(["format.js:default", "main.js:Renderer.transform"]);
	});

	it("uses native method ranges and imported aliases in Python and Rust", () => {
		const sources = graph({
			"worker.py": [
				"from config import CAP as limit\nclass Job:\n    def run(self):\n        return limit\n    def stop(self): pass",
				{ config: "config.py" },
			],
			"config.py": ["CAP = 5"],
			"lib.rs": [
				"use crate::config::CAP as LIMIT;\nimpl Worker {\n    pub fn run(&self) -> usize {\n        LIMIT\n    }\n}",
				{ "crate::config::CAP": "config.rs" },
			],
			"config.rs": ["pub const CAP: usize = 5;"],
		});
		for (const [target, end, path] of [
			["Job.run", 4, "config.py"],
			["Worker.run", 5, "config.rs"],
		] as const) {
			const decl = resolveTarget(sources, target);
			expect(decl).toMatchObject({ kind: "function", start: 3, end });
			expect(dependencies(sources, decl).map(d => `${d.file.path}:${d.name}`)).toEqual([`${path}:CAP`]);
		}
	});
});
