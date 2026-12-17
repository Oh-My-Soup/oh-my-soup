import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { BUILTIN_TOOLS, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { ContractTool } from "@oh-my-soup/pi-coding-agent/tools/insight/contract";
import { WriteTool } from "@oh-my-soup/pi-coding-agent/tools/write";
import { TempDir } from "@oh-my-soup/pi-utils";

function sessionFor(dir: TempDir): ToolSession {
	return {
		cwd: dir.absolute(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		settings: Settings.isolated(),
	};
}

function text(result: AgentToolResult): string {
	return result.content.find(block => block.type === "text")?.text ?? "";
}

describe("contract", () => {
	it("shares one local API across sessions, closes over private types and rejects a stale whole-file pin", async () => {
		await using dir = await TempDir.create("@contract-local-");
		const parent = sessionFor(dir);
		const child = sessionFor(dir);
		child.localProtocolOptions = parent.localProtocolOptions = { getArtifactsDir: () => dir.join("parent") };
		child.getArtifactsDir = () => dir.join("child");
		const path = "local://api.d.ts";
		const content = [
			"type Key = string | number; interface RecordRow { key: Key; next?: RecordRow }",
			"export declare function load(key: Key): RecordRow; export type Extra = boolean;",
		].join("\n");
		const write = new WriteTool(parent);
		await write.execute("share", { path, content });
		const tool = new ContractTool(child);
		const subset = { path, symbols: ["load"] };
		const first = text(await tool.execute("read", subset));
		expect(first).toContain("type Key = string | number;");
		expect(first).toContain("interface RecordRow");
		expect(first).toContain("function load");
		expect(first).not.toContain("Extra");
		const revision = /revision (\w+)/.exec(first)?.[1];
		expect(revision).toBeDefined();
		expect(text(await new ContractTool(parent).execute("all", { path, revision }))).toContain("Extra");
		await write.execute("revise", { path, content: content.replace("boolean", "number") });
		const stale = await tool.execute("pin", { ...subset, revision, implementation: "not-created.ts" });
		expect(stale.isError).toBe(true);
		expect(text(stale)).toContain("STALE");
	});

	it("allows reads but refuses an unauthorized checker, plan execution and excluded paths", async () => {
		await using dir = await TempDir.create("@contract-gates-");
		const session = sessionFor(dir);
		const tool = new ContractTool(session);
		const args = { path: "api.ts", implementation: "impl.ts" };
		await Bun.write(dir.join("api.ts"), "export type Value = number;");
		await Bun.write(dir.join("impl.ts"), "export type Value = number;");
		expect(tool.approval({ path: args.path })).toBe("read");
		expect(tool.approval(args)).toBe("exec");
		await expect(tool.execute("blocked", args)).rejects.toThrow("bash enabled");
		session.getPlanModeState = () => ({ enabled: true, planFilePath: "local://plan.md" });
		await expect(tool.execute("plan", args)).rejects.toThrow("Plan mode");
		expect(text(await tool.execute("read", { path: args.path }))).toContain("Value");
		await Bun.write(dir.join("secrets.ts"), "export type Private = number;");
		await expect(tool.execute("secret", { path: "secrets.ts" })).rejects.toThrow("Not an indexed");
		await expect(tool.execute("escape", { path: "../api.ts" })).rejects.toThrow("Not an indexed");
	});

	it("rejects a local:// directory link even when its target stays inside the session", async () => {
		await using dir = await TempDir.create("@contract-link-");
		const session = sessionFor(dir);
		session.localProtocolOptions = { getArtifactsDir: () => dir.absolute() };
		await Bun.write(dir.join("local/real/api.ts"), "export type Row = number;");
		await fs.symlink(dir.join("local/real"), dir.join("local/link"), "junction");
		const tool = new ContractTool(session);
		await expect(tool.execute("link", { path: "local://link/api.ts" })).rejects.toThrow("without links");
	});

	it("checks structural types, generic aliases, function variance and missing exports without running modules", async () => {
		// Keep the fixture under the repo so the real installed tsrs package resolves.
		await using dir = await TempDir.create(path.join(import.meta.dir, "contract-types-"));
		const session = sessionFor(dir);
		const bash = (await BUILTIN_TOOLS.bash(session)) ?? undefined;
		session.getToolForEvalBridge = name => (name === "bash" ? bash : undefined);
		const tool = new ContractTool(session);
		const args = { path: "api.d.ts", implementation: "impl.ts" };
		await Bun.write(
			dir.join(args.path),
			[
				"export interface Row { id: number }",
				"export type Envelope<T> = { item: T };",
				"export function load(id: string | number): Row;",
				"export const version: string;",
			].join("\n"),
		);
		await Bun.write(dir.join("types.ts"), "export type Data = { title: string; id: number };");
		await Bun.write(
			dir.join(args.implementation),
			[
				'import type { Data } from "./types";',
				"export type Row = Data;",
				"export interface Envelope<V> { item: V; created: number }",
				"export const load = (value: unknown): Data => ({ title: String(value), id: 1 });",
				'export const version = "1";',
				'throw new Error("must not execute");',
			].join("\n"),
		);
		expect(text(await tool.execute("valid", args))).toContain("Compatible:");
		await Bun.write(
			dir.join(args.implementation),
			[
				"export type Row = { id: string };",
				"export type Envelope<V> = { item: number };",
				"export const load = (id: number) => ({ id });",
			].join("\n"),
		);
		const mismatch = await tool.execute("drift", args);
		expect(mismatch.isError).toBe(true);
		const report = text(mismatch);
		expect(report).toContain("Incompatible: Row");
		expect(report).toContain("Incompatible: Envelope");
		expect(report).toContain("Incompatible: load");
		expect(report).toContain("Missing: version");
		expect((await fs.readdir(dir.absolute())).sort()).toEqual(["api.d.ts", "impl.ts", "types.ts"]);
	}, 30_000);
});
