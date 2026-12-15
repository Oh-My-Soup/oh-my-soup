import { describe, expect, it } from "bun:test";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { sourceGraph } from "@oh-my-soup/pi-coding-agent/tools/insight/graph";
import { references } from "@oh-my-soup/pi-coding-agent/tools/insight/references";
import { resolveTarget } from "@oh-my-soup/pi-coding-agent/tools/insight/symbols";
import { TempDir } from "@oh-my-soup/pi-utils";

function sessionFor(dir: TempDir): ToolSession {
	return {
		cwd: dir.path(),
		enableLsp: false,
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		settings: Settings.isolated(),
	};
}

describe("inferred reference evidence", () => {
	it("follows aliased exports through cyclic barrels without counting shadowed or unrelated names", async () => {
		await using dir = await TempDir.create("@oms-reference-aliases-");
		await Bun.write(dir.join("origin.ts"), "export function emit() {}\nemit();\nexport const other = 1;\n");
		await Bun.write(dir.join("renamed.ts"), 'export { emit as deliver } from "./origin";\n');
		await Bun.write(dir.join("index.ts"), 'export * from "./renamed";\nexport * from "./cycle";\n');
		await Bun.write(dir.join("cycle.ts"), 'export * from "./index";\n');
		await Bun.write(
			dir.join("consumer.ts"),
			`import { deliver as send } from "./index";
import * as api from "./cycle";
send();
api.deliver();
function local(send: () => void) { send(); }
const label = "send()"; // api.deliver()
other.send();
`,
		);
		await Bun.write(dir.join("other.ts"), "export function emit() {}\n");
		await Bun.write(
			dir.join("wrong.ts"),
			'import { other } from "./origin";\nimport { emit } from "./other";\nemit();\n',
		);
		const session = sessionFor(dir);
		const graph = await sourceGraph(session);
		const result = await references(session, graph, resolveTarget(graph, "emit", "origin.ts"));
		expect(result.locations.map(r => `${r.source} ${r.path}:${r.line}`).sort()).toEqual([
			"inferred consumer.ts:3",
			"inferred consumer.ts:4",
			"inferred origin.ts:2",
		]);
	});

	it("attributes a qualified method to its class and typed or constructed instances, not every receiver", async () => {
		await using dir = await TempDir.create("@oms-reference-methods-");
		await Bun.write(
			dir.join("sink.ts"),
			`export class Sink {
  write() {}
  flush() { this.write(); }
}
export class Other {
  write() {}
  flush() { this.write(); }
}
`,
		);
		await Bun.write(
			dir.join("consumer.ts"),
			`import { Sink as Output, Other } from "./sink";
const stream = new Output();
stream.write();
function unrelated(stream: Other) { stream.write(); }
new Other().write();
function copy(dest: Output) { dest.write(); }
new Output().write();
`,
		);
		const session = sessionFor(dir);
		const graph = await sourceGraph(session);
		const result = await references(session, graph, resolveTarget(graph, "Sink.write", "sink.ts"));
		expect(result.locations.map(r => `${r.path}:${r.line}`).sort()).toEqual([
			"consumer.ts:3",
			"consumer.ts:6",
			"consumer.ts:7",
			"sink.ts:3",
		]);
	});

	it("points file-only targets at the actual import sites, including side effects and re-exports", async () => {
		await using dir = await TempDir.create("@oms-reference-modules-");
		await Bun.write(dir.join("setup.ts"), "export const ready = true;\n");
		await Bun.write(dir.join("start.ts"), '// import "./setup";\nimport "./setup";\n');
		await Bun.write(dir.join("index.ts"), 'export * from "./setup";\n');
		const session = sessionFor(dir);
		const graph = await sourceGraph(session);
		const result = await references(session, graph, resolveTarget(graph, "setup.ts"));
		expect(result.locations.map(r => `${r.path}:${r.line}`).sort()).toEqual(["index.ts:1", "start.ts:2"]);
	});
});
