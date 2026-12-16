import { describe, expect, it } from "bun:test";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { countTokens } from "@oh-my-soup/pi-natives";
import { TempDir } from "@oh-my-soup/pi-utils";
import { SurveyTool } from "../../src/tools/insight/survey";

function toolFor(dir: TempDir): SurveyTool {
	return new SurveyTool({
		cwd: dir.path(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		settings: Settings.isolated(),
	});
}

function textOf(result: AgentToolResult): string {
	return result.content.flatMap(block => (block.type === "text" ? [block.text] : [])).join("\n");
}

describe("survey", () => {
	it("maps a subsystem across its barrel, state owner, outgoing imports and incoming consumers", async () => {
		await using dir = await TempDir.create("@oms-survey-subsystem-");
		await Bun.write(dir.join("auth/index.ts"), '// Public API\nexport { Session } from "./session";\n');
		await Bun.write(
			dir.join("auth/session.ts"),
			[
				'import { load } from "../api";',
				'import { randomUUID } from "node:crypto";',
				"export class Session {",
				"  #cache = new Map<string, string>();",
				"  start() { this.#cache.set(randomUUID(), load()); }",
				"  dispose() { this.#cache.clear(); }",
				"}",
			].join("\n"),
		);
		await Bun.write(dir.join("api.ts"), 'export const load = () => "value";');
		await Bun.write(dir.join("app.ts"), '\nimport { Session } from "./auth";\nexport const client = new Session();');
		await Bun.write(dir.join("auth.test.ts"), 'import { Session } from "./auth";\nnew Session().dispose();');
		await Bun.write(dir.join("app.test.ts"), 'import { client } from "./app";\nclient.start();');
		await Bun.write(dir.join("authority/index.ts"), "export class Other {}\n");
		const tool = toolFor(dir);
		const text = textOf(await tool.execute("subsystem", { path: "./auth/" }));
		expect(text).toContain("1 internal, 1 outgoing, 2 incoming");
		expect(text).toContain("heuristic");
		expect(text).toContain("Read 1: auth/index.ts:2");
		expect(text).toContain("Read 2: auth/session.ts:3");
		expect(text).toContain("Entry: auth/index.ts:2");
		expect(text).toContain("Public: auth/index.ts:2 Session");
		expect(text).toContain("State owner: auth/session.ts:4 Session.#cache");
		expect(text).toContain("Lifecycle: auth/session.ts:5 Session.start");
		expect(text).toContain("Lifecycle: auth/session.ts:6 Session.dispose");
		expect(text).toContain("Internal: auth/index.ts:2 → auth/session.ts");
		expect(text).toContain("Outgoing: auth/session.ts:1 → api.ts");
		expect(text).toContain("External?: auth/session.ts:2 → node:crypto");
		expect(text).toContain("Consumer: app.ts:2 → auth/index.ts");
		expect(text).toContain("Test: auth.test.ts:1 → auth/index.ts");
		expect(text).toContain("Test (2 hops): app.test.ts:1 → app.ts");
		expect(text).toContain("Hub: auth/index.ts:2 (2 in, 1 out)");
		expect(text).not.toContain("authority/");

		const file = textOf(await tool.execute("file", { path: "auth\\session.ts" }));
		expect(file).toContain("Consumer: auth/index.ts:2 → auth/session.ts");
		expect(file).toContain("Test (3 hops): app.test.ts:1 → app.ts");
		expect(file).not.toContain("Public: auth/index.ts");
	});

	it("keeps a deterministic reading target and notice under a small native token budget", async () => {
		await using dir = await TempDir.create("@oms-survey-budget-");
		await Bun.write(dir.join("engine.ts"), "export function start() {}\n");
		for (let i = 0; i < 30; i++) {
			await Bun.write(dir.join(`client-${i}.ts`), 'import { start } from "./engine";\nstart();');
		}
		const tool = toolFor(dir);
		const full = textOf(await tool.execute("root", {}));
		expect(full).toMatch(/Partial: symbols in \d+\/31/);
		expect(full).toContain("Hub: engine.ts:1 (30 in, 0 out)");
		const budget = 64;
		const small = textOf(await tool.execute("small", { budget }));
		expect(countTokens(small)).toBeLessThanOrEqual(budget);
		expect(small).toContain("Read 1: engine.ts:1");
		expect(small).toContain("Partial: token budget");
		expect(textOf(await tool.execute("again", { path: ".", budget }))).toBe(small);
	});
});
