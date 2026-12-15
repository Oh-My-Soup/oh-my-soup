import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { affected, sourceGraph } from "@oh-my-soup/pi-coding-agent/tools/insight/graph";
import { TempDir } from "@oh-my-soup/pi-utils";

function session(dir: TempDir): ToolSession {
	return {
		cwd: dir.path(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		settings: Settings.isolated(),
	};
}

describe("workspace source graph", () => {
	it("finds a test behind type-only barrels and cycles without counting quoted examples as consumers", async () => {
		await using dir = await TempDir.create("@oms-graph-types-");
		await Bun.write(
			dir.join("lib/package.json"),
			JSON.stringify({ name: "@org/lib", exports: { "./*": "./src/*" } }),
		);
		await Bun.write(dir.join("lib/src/model.ts"), 'import "./api";\r\nexport type Model = string;\r\n');
		await Bun.write(dir.join("lib/src/api/index.ts"), 'export type { Model } from "../model.js";');
		await Bun.write(dir.join("use.ts"), 'import type { Model } from "@org/lib/api"; export type Value = Model;');
		await Bun.write(dir.join("use.test.ts"), 'export * from "./use";');
		await Bun.write(dir.join("example.ts"), 'const snippet = `import type { Model } from "./lib/src/model";`;');
		const graph = await sourceGraph(session(dir));
		const model = "lib/src/model.ts";
		expect(graph.files.get(model)?.text).toBe('import "./api";\nexport type Model = string;\n');
		expect(graph.files.get("use.ts")?.modules?.get("@org/lib/api")).toBe("lib/src/api/index.ts");
		expect(graph.files.get("use.test.ts")?.test).toBe(true);
		expect(Object.fromEntries(affected(graph, [model], 10))).toEqual({
			[model]: 0,
			"lib/src/api/index.ts": 1,
			"use.ts": 2,
			"use.test.ts": 3,
		});
		expect(affected(graph, [model], 2).has("use.test.ts")).toBe(false);
		expect(affected(graph, [model, "use.ts"], 1).get("use.test.ts")).toBe(1);
	});

	it("links inline type aliases and mixed imports without treating type syntax in strings or comments as edges", async () => {
		await using dir = await TempDir.create("@oms-graph-mixed-");
		await Bun.write(dir.join("types.ts"), "export type Id = string;");
		await Bun.write(dir.join("mixed.ts"), "export type Count = number; export const initial = 0;");
		await Bun.write(dir.join("barrel.ts"), 'export { type Id as Key } from "./types";');
		await Bun.write(
			dir.join("entry.ts"),
			[
				'import { type Key as K } from "./barrel";',
				'import { initial, type Count as C } from "./mixed";',
				"export const counts: Record<K, C> = { first: initial };",
			].join("\n"),
		);
		await Bun.write(
			dir.join("example.ts"),
			[
				'import /* comment */ type { Id } from /* comment */ "./types";',
				'// export type * from "./mixed";',
				'const text: Id = `import { type Key } from "./barrel";`;',
				'/* import type { Count } from "./mixed"; */',
			].join("\n"),
		);
		const graph = await sourceGraph(session(dir));
		expect(graph.gaps).toEqual([]);
		expect(graph.files.get("barrel.ts")?.imports).toEqual(["types.ts"]);
		expect(graph.files.get("entry.ts")?.imports.toSorted()).toEqual(["barrel.ts", "mixed.ts"]);
		expect(graph.files.get("example.ts")?.imports).toEqual(["types.ts"]);
	});

	it("links executable scripts to static, type-only, dynamic and CommonJS dependencies", async () => {
		await using dir = await TempDir.create("@oms-graph-scripts-");
		await Bun.write(dir.join("shared.ts"), "export const value = 1;");
		await Bun.write(dir.join("types.ts"), "export type Options = {};");
		await Bun.write(dir.join("lazy.ts"), "export const load = () => 1;");
		await Bun.write(dir.join("legacy.cjs"), "module.exports = 1;");
		await Bun.write(dir.join("example.ts"), "export const example = 1;");
		await Bun.write(
			dir.join("scripts/compare.ts"),
			[
				"#!/usr/bin/env bun",
				'import { value } from "../shared";',
				'import type { Options } from "../types";',
				'const snippet = `import { example } from "../example";`;',
				'// require("../example")',
				'export const run = (options: Options) => import("../lazy").then(m => m.load() + value);',
			].join("\r\n"),
		);
		await Bun.write(
			dir.join("scripts/cli.js"),
			'#!/usr/bin/env node\nimport "../shared";\nconst load = () => require("../legacy.cjs");',
		);
		const graph = await sourceGraph(session(dir));
		expect(graph.gaps).toEqual([]);
		expect(graph.files.get("scripts/compare.ts")?.imports.toSorted()).toEqual(["lazy.ts", "shared.ts", "types.ts"]);
		expect(graph.files.get("scripts/cli.js")?.imports.toSorted()).toEqual(["legacy.cjs", "shared.ts"]);
		expect(graph.consumers.get("shared.ts")).toEqual(["scripts/cli.js", "scripts/compare.ts"]);
		expect(graph.consumers.has("example.ts")).toBe(false);
	});

	it("reports malformed scripts rather than treating recovered import text as an edge", async () => {
		await using dir = await TempDir.create("@oms-graph-malformed-");
		await Bun.write(dir.join("dependency.ts"), "export const value = 1;");
		await Bun.write(dir.join("broken.ts"), '#!/usr/bin/env bun\nimport { value from "./dependency";');
		const graph = await sourceGraph(session(dir));
		expect(graph.gaps).toEqual(["Incomplete static import parsing in 1 files"]);
		expect(graph.consumers.has("dependency.ts")).toBe(false);
	});

	it("refreshes same-size rewrites with restored mtime and relinks untouched consumers on addition and removal", async () => {
		await using dir = await TempDir.create("@oms-graph-refresh-");
		const context = session(dir);
		const consumer = dir.join("entry.ts");
		await Bun.write(consumer, 'export * from "./one";');
		await Bun.write(dir.join("one.ts"), "export const n = 1;");
		await Bun.write(dir.join("two/index.ts"), "export const n = 2;");
		const stamp = await fs.stat(consumer);
		const before = await sourceGraph(context);
		expect(before.consumers.get("one.ts")).toEqual(["entry.ts"]);
		await Bun.write(consumer, 'export * from "./two";');
		await fs.utimes(consumer, stamp.atime, stamp.mtime);
		const edited = await sourceGraph(context);
		expect(edited.revision).not.toBe(before.revision);
		expect(edited.consumers.has("one.ts")).toBe(false);
		expect(edited.consumers.get("two/index.ts")).toEqual(["entry.ts"]);
		await Bun.write(dir.join("two.ts"), "export const n = 3;");
		const added = await sourceGraph(context);
		expect(added.consumers.get("two.ts")).toEqual(["entry.ts"]);
		expect(added.consumers.has("two/index.ts")).toBe(false);
		await fs.unlink(dir.join("two.ts"));
		const removed = await sourceGraph(context);
		expect(removed.files.get("entry.ts")?.imports).toEqual(["two/index.ts"]);
		expect(removed.revision).toBe(edited.revision);
	});

	it("rebinds path aliases on configuration edits and invalidates verification on lock-only edits", async () => {
		await using dir = await TempDir.create("@oms-graph-config-");
		const context = session(dir);
		const config = (name: string) => JSON.stringify({ compilerOptions: { paths: { "@/*": [`${name}/*`] } } });
		await Bun.write(dir.join("tsconfig.json"), config("one"));
		await Bun.write(dir.join("main.ts"), 'import "@/lib";');
		await Bun.write(dir.join("one/lib.ts"), "export const n = 1;");
		await Bun.write(dir.join("two/lib.ts"), "export const n = 2;");
		await Bun.write(dir.join("bun.lock"), '{"lockfileVersion":0}');
		const before = await sourceGraph(context);
		expect(before.files.get("main.ts")?.imports).toEqual(["one/lib.ts"]);
		await Bun.write(dir.join("tsconfig.json"), config("two"));
		const rebound = await sourceGraph(context);
		expect(rebound.files.get("main.ts")?.imports).toEqual(["two/lib.ts"]);
		expect(rebound.revision).not.toBe(before.revision);
		await Bun.write(dir.join("bun.lock"), '{"lockfileVersion":1}');
		const locked = await sourceGraph(context);
		expect(locked.files.has("bun.lock")).toBe(false);
		expect(locked.revision).not.toBe(rebound.revision);
	});

	it("links grouped Rust uses, external modules and Python package-relative imports to tests", async () => {
		await using dir = await TempDir.create("@oms-graph-languages-");
		await Bun.write(dir.join("src/lib.rs"), "pub mod math;\nmod calc;");
		await Bun.write(dir.join("src/math/mod.rs"), "pub fn sum() {}\npub fn diff() {}");
		await Bun.write(dir.join("src/calc.rs"), "pub(crate) use crate::math::{sum as add, diff};");
		await Bun.write(dir.join("src/pkg/__init__.py"), "from . import value\n");
		await Bun.write(dir.join("src/pkg/value.py"), "count = 1\n");
		await Bun.write(dir.join("test_value.py"), "from pkg import value as data\n");
		const graph = await sourceGraph(session(dir));
		expect(graph.files.get("src/lib.rs")?.imports).toContain("src/math/mod.rs");
		expect(graph.files.get("src/calc.rs")?.imports).toEqual(["src/math/mod.rs"]);
		expect(graph.files.get("src/pkg/__init__.py")?.imports).toEqual(["src/pkg/value.py"]);
		expect(graph.files.get("test_value.py")?.test).toBe(true);
		expect(graph.consumers.get("src/pkg/value.py")).toContain("test_value.py");
	});

	it("omits ignored, credential, binary and symlink targets and refuses a disk snapshot for managed reads", async () => {
		await using dir = await TempDir.create("@oms-graph-admission-");
		const context = session(dir);
		await Bun.write(dir.join(".gitignore"), "ignored/\n");
		await Bun.write(dir.join("ignored/input.ts"), "export const n = 1;");
		await Bun.write(dir.join("credentials.ts"), "export const n = 2;");
		await Bun.write(dir.join("binary.ts"), new Uint8Array([0, 1, 2]));
		await Bun.write(dir.join("entry.ts"), 'import "./ignored/input";');
		if (process.platform !== "win32") {
			await fs.symlink("ignored/input.ts", dir.join("link.ts"));
			await fs.symlink("ignored", dir.join("linked"));
		}
		const graph = await sourceGraph(context);
		expect([...graph.files.keys()]).toEqual(["entry.ts"]);
		expect(graph.gaps.join(" ")).toContain("binary");
		expect(graph.revisionIncomplete).toBe(true);
		await fs.unlink(dir.join("binary.ts"));
		const complete = await sourceGraph(context);
		expect(complete.gaps.join(" ")).toContain("unresolved");
		expect(complete.revisionIncomplete).toBe(false);
		context.getClientBridge = () => ({ capabilities: { readTextFile: true }, readTextFile: async () => "editor" });
		await expect(sourceGraph(context)).rejects.toThrow(/ACP/);
	});
});
