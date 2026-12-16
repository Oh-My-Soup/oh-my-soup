import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import {
	getEvidenceScope,
	isLocalVerification,
	readVerification,
	type VerificationEvidence,
	writeVerification,
} from "@oh-my-soup/pi-coding-agent/tools/insight/evidence";
import { sourceGraph } from "@oh-my-soup/pi-coding-agent/tools/insight/graph";
import {
	bindings,
	declarationPosition,
	declarationRoot,
	dependencies,
	resolveTarget,
} from "@oh-my-soup/pi-coding-agent/tools/insight/symbols";
import { TempDir } from "@oh-my-soup/pi-utils";

function session(cwd: string, artifacts: string | null): ToolSession {
	return {
		cwd,
		hasUI: false,
		getArtifactsDir: () => artifacts,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		settings: Settings.isolated(),
	};
}

function passing(revision: string): VerificationEvidence {
	return {
		revision,
		paths: ["lib.ts"],
		agent: "Builder",
		at: Date.now(),
		passed: true,
		diagnostics: [],
		selection: "a".repeat(64),
	};
}

describe("shared insight evidence", () => {
	it("shares the latest historical result only within the same artifact tree and real workspace", async () => {
		await using dir = await TempDir.create("@oms-evidence-scope-");
		const artifacts = dir.join("session");
		const writer = session(dir.join("one"), artifacts);
		const sibling = session(dir.join("one"), artifacts);
		const other = session(dir.join("two"), artifacts);
		for (const root of ["one", "two"]) await Bun.write(dir.join(root, "lib.ts"), "export const x = 1;");
		const run = passing((await sourceGraph(writer)).revision);
		expect((await sourceGraph(other)).revision).toBe(run.revision);
		await writeVerification(writer, run);
		const prior = await readVerification(sibling, run.revision);
		expect(prior).toEqual(run);
		expect(isLocalVerification(prior!)).toBe(true);
		expect(await readVerification(other, run.revision)).toBeUndefined();
		expect(await readVerification(session(writer.cwd, dir.join("other")), run.revision)).toBeUndefined();
		await Bun.write(dir.join("one/lib.ts"), "export const x = 2;");
		const revision = (await sourceGraph(sibling)).revision;
		const stale = await readVerification(sibling, revision);
		expect(stale?.revision).toBe(run.revision);
		expect(isLocalVerification(stale!)).toBe(false);
		const fingerprint = `#1,#2 TS1001 sha256:${"b".repeat(64)}`;
		await writeVerification(sibling, {
			...run,
			revision,
			at: Date.now(),
			passed: false,
			diagnostics: [fingerprint, "PASSWORD=do-not-share", "\x1b[31mraw source"],
		});
		expect(await readVerification(writer, run.revision)).toMatchObject({
			revision,
			passed: false,
			diagnostics: [fingerprint],
		});
		expect(isLocalVerification(prior!)).toBe(false);
		const bytes = await fs.readFile(dir.join("session/.insight/evidence.sqlite"));
		expect(bytes.includes("do-not-share")).toBe(false);
		expect(bytes.includes("raw source")).toBe(false);
	});

	it("hydrates same-line declarations and rebinds unchanged importers after alias and content edits", async () => {
		await using dir = await TempDir.create("@oms-evidence-graph-");
		const participant = () => session(dir.join("project"), dir.join("artifacts"));
		const config = (target: string) => JSON.stringify({ compilerOptions: { paths: { "@lib": [target] } } });
		await Bun.write(dir.join("project/tsconfig.json"), config("one"));
		await Bun.write(dir.join("project/one.ts"), "export const item = 1;");
		await Bun.write(dir.join("project/two.ts"), "export const item = 2;");
		const entry = dir.join("project/use.ts");
		const source = 'import { item } from "@lib";\nexport const a = 0, b = item; // PRIVATE_SOURCE';
		await Bun.write(entry, source);
		const original = resolveTarget(await sourceGraph(participant()), "b");
		const sibling = participant();
		const graph = await sourceGraph(sibling);
		const restored = resolveTarget(graph, "b");
		expect(restored.file).not.toBe(original.file);
		expect(declarationPosition(restored)).toEqual(declarationPosition(original));
		expect(declarationRoot(restored)?.start).toBe(source.indexOf("b = item"));
		expect(dependencies(graph, restored).map(d => d.file.path)).toEqual(["one.ts"]);
		await Bun.write(dir.join("project/tsconfig.json"), config("two"));
		const rebound = await sourceGraph(participant());
		expect(dependencies(rebound, resolveTarget(rebound, "b")).map(d => d.file.path)).toEqual(["two.ts"]);
		await Bun.write(entry, source.replace(";\nexport", "; export"));
		const edited = await sourceGraph(sibling);
		expect(resolveTarget(edited, "b").start).toBe(1);
		expect(resolveTarget(await sourceGraph(participant()), "b").start).toBe(1);
		const bytes = await fs.readFile(dir.join("artifacts/.insight/evidence.sqlite"));
		expect(bytes.includes("PRIVATE_SOURCE")).toBe(false);
	});

	it("recomputes Python alias ownership when a symbol becomes a submodule", async () => {
		await using dir = await TempDir.create("@oms-evidence-native-");
		const participant = () => session(dir.join("project"), dir.join("artifacts"));
		await Bun.write(dir.join("project/pkg/__init__.py"), "child = 42\n");
		await Bun.write(dir.join("project/app.py"), "from pkg import child as alias\n");
		async function alias() {
			const graph = await sourceGraph(participant());
			return bindings(graph.files.get("app.py")!).imports.get("alias");
		}
		expect(await alias()).toMatchObject({ name: "child", source: "pkg" });
		await Bun.write(dir.join("project/pkg/child.py"), "value = 1\n");
		expect(await alias()).toMatchObject({ name: "*", source: "pkg.child" });
		await fs.unlink(dir.join("project/pkg/child.py"));
		expect(await alias()).toMatchObject({ name: "child", source: "pkg" });
	});

	it("treats corrupt records as misses, without dropping files or blessing disk-only reports", async () => {
		await using dir = await TempDir.create("@oms-evidence-damage-");
		const participant = () => session(dir.join("project"), dir.join("artifacts"));
		await Bun.write(dir.join("project/lib.ts"), "export const answer = 42;");
		await Bun.write(dir.join("project/index.ts"), 'export * from "./lib";');
		const graph = await sourceGraph(participant());
		resolveTarget(graph, "answer");
		const run = passing(graph.revision);
		await writeVerification(participant(), run);
		{
			using db = new Database(dir.join("artifacts/.insight/evidence.sqlite"));
			const rows = db.query<{ value: string }, []>("SELECT value FROM evidence WHERE at = 0").all();
			expect(rows.some(row => row.value.includes('"declarations"'))).toBe(true);
			expect(rows.some(row => row.value.includes('"targets"'))).toBe(true);
			const { key } = db.query<{ key: string }, []>("SELECT key FROM evidence WHERE at > 0").get()!;
			const value = JSON.stringify({ ...run, agent: "Other" });
			const checksum = new Bun.CryptoHasher("sha256").update(key).update(value).digest("hex");
			db.run("UPDATE evidence SET value = ?, checksum = ? WHERE key = ?", [value, checksum, key]);
			const advisory = await readVerification(participant(), run.revision);
			expect(advisory?.agent).toBe("Other");
			expect(isLocalVerification(advisory!)).toBe(false);
			db.run("UPDATE evidence SET value = '{}'");
		}
		expect(await readVerification(participant(), run.revision)).toBeUndefined();
		const repaired = await sourceGraph(participant());
		expect(repaired.consumers.get("lib.ts")).toEqual(["index.ts"]);
		expect(resolveTarget(repaired, "answer").start).toBe(1);
	});

	it("does not retain a formerly admitted source once another path aliases its inode", async () => {
		await using dir = await TempDir.create("@oms-evidence-alias-");
		const participant = session(dir.join("project"), dir.join("artifacts"));
		const file = dir.join("project/lib.ts");
		await Bun.write(file, "export const answer = 42;");
		const before = await sourceGraph(participant);
		expect(resolveTarget(before, "answer").start).toBe(1);
		await fs.link(file, dir.join("outside.ts"));
		const after = await sourceGraph(participant);
		expect(after.files.has("lib.ts")).toBe(false);
		expect(after.revisionIncomplete).toBe(true);
	});

	it("does not create storage without a session, inside the workspace, or for managed reads", async () => {
		await using dir = await TempDir.create("@oms-evidence-storage-");
		const cwd = dir.join("project");
		await Bun.write(dir.join("project/lib.ts"), "export const n = 1;");
		const local = session(cwd, null);
		const run = passing((await sourceGraph(local)).revision);
		const inside = session(cwd, dir.join("project/nested"));
		const managed = session(cwd, dir.join("artifacts"));
		managed.getClientBridge = () => ({ capabilities: { readTextFile: true }, readTextFile: async () => "editor" });
		for (const context of [local, inside, managed]) {
			expect(getEvidenceScope(context)).toBeUndefined();
			await writeVerification(context, run);
			expect(await readVerification(context, run.revision)).toBeUndefined();
		}
		expect((await sourceGraph(inside)).revision).toBe(run.revision);
		expect(await fs.readdir(cwd)).toEqual(["lib.ts"]);
		expect(await fs.readdir(dir.path())).toEqual(["project"]);
	});
});
