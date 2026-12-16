import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { countTokens } from "@oh-my-soup/pi-natives";
import * as vcs from "@oh-my-soup/pi-natives/vcs";
import { TempDir } from "@oh-my-soup/pi-utils";
import { ChangeJournal, readSnapshot } from "../../src/commit/selective/journal";
import type { ToolSession } from "../../src/tools";
import { resolveApproval } from "../../src/tools/approval";
import { ChangesTool } from "../../src/tools/insight/changes";
import { writeVerification } from "../../src/tools/insight/evidence";
import { sourceGraph } from "../../src/tools/insight/graph";

function text(result: AgentToolResult): string {
	return result.content.flatMap(block => (block.type === "text" ? [block.text] : [])).join("\n");
}

async function workspace(dir: TempDir, initial: Record<string, string> = {}) {
	// Minimal unborn checkout; keep the shared session artifacts outside the worktree.
	const cwd = dir.join("repo");
	const artifacts = dir.join("artifacts");
	await fs.mkdir(path.join(cwd, ".git/objects"), { recursive: true });
	await fs.mkdir(path.join(cwd, ".git/refs/heads"), { recursive: true });
	await Bun.write(path.join(cwd, ".git/HEAD"), "ref: refs/heads/main\n");
	await Bun.write(
		path.join(cwd, ".git/config"),
		`[core]
	bare = false
	autocrlf = false
	hooksPath = disabled-hooks
[user]
	name = Test
	email = test@example.com
[commit]
	gpgSign = false
`,
	);
	const repo = vcs.requireGit(cwd);
	const file = (name: string) => path.join(cwd, name);
	if (Object.keys(initial).length) {
		for (const [name, source] of Object.entries(initial)) await Bun.write(file(name), source);
		await repo.stageFiles(Object.keys(initial));
		await repo.commitCreate("seed", { noVerify: true });
	}
	const journal = ChangeJournal.at(artifacts);
	const session: ToolSession = {
		cwd,
		hasUI: false,
		settings: Settings.isolated(),
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		getArtifactsDir: () => artifacts,
		getAgentId: () => "Worker",
	};
	async function edit(agent: string, name: string, after: string | null) {
		const absolute = file(name);
		const snapshot = await readSnapshot(absolute);
		if (!snapshot) throw new Error(`Unreadable fixture: ${name}`);
		if (after === null) await fs.unlink(absolute);
		else await Bun.write(absolute, after);
		journal.recordChange({
			agent,
			parent: "Main",
			tool: snapshot.text === null ? "write" : "edit",
			path: absolute,
			before: snapshot.text,
			beforeMtimeMs: snapshot.mtimeMs,
			after,
		});
	}
	return { session, repo, journal, file, edit, tool: new ChangesTool(session) };
}

describe("changes", () => {
	it("distinguishes separate hunks from adjacent edits and actual overwrites across sibling agents", async () => {
		await using dir = await TempDir.create("@changes-agents-");
		const { file, tool, edit, journal, repo } = await workspace(dir, {
			"apart.ts": "export function first() { return 0; }\n// anchor\nexport const last = 0;\n",
			"adjacent.txt": "old a\nold b\n",
			"over.txt": "original\n",
		});
		await edit("Worker", "apart.ts", "export function first() { return 1; }\n// anchor\nexport const last = 0;\n");
		await edit("Peer", "apart.ts", "export function first() { return 1; }\n// anchor\nexport const last = 2;\n");
		await edit("Worker", "adjacent.txt", "new a\nold b\n");
		await edit("Peer", "adjacent.txt", "new a\nnew b\n");
		await edit("Worker", "over.txt", "one\n");
		await edit("Peer", "over.txt", "two\n");
		await Bun.write(file("over.txt"), "unrecorded replacement\n");
		await Bun.write(file("mine.txt"), "private staged edit\n");
		await repo.stageFiles(["mine.txt"]);
		const index = await repo.diffText({ cached: true });
		const head = await repo.headSha();
		const records = await journal.read();
		const report = text(await tool.execute("session", { include: ["symbols", "conflicts"] }));
		expect(report).toContain("caller: Worker");
		expect(report).not.toContain("mine.txt");
		expect(report).toMatch(/apart\.ts.*Worker\/edit.*Peer\/edit/);
		expect(report).toMatch(/:1 \+1 -1 Worker\s+:3 \+1 -1 Peer\s+same file only/);
		expect(report).toMatch(/~ function first apart\.ts:1/);
		expect(report).toContain("shared hunk :1: Worker, Peer");
		expect(report).toContain("overlap: Peer over Worker");
		expect(report).toMatch(/overlap: unrecorded after edits .* over Peer/);
		expect(report.match(/overlap:/g)).toHaveLength(2);
		const grouped = text(await tool.execute("agents", { scope: "workspace", group: "agent", include: [] }));
		expect(grouped).toMatch(/agent Worker:[\s\S]*apart\.ts[^\n]*\n +:1 \+1 -1/);
		expect(grouped).toMatch(/agent Peer:[\s\S]*apart\.ts[^\n]*\n +:3 \+1 -1/);
		expect(grouped).toMatch(/unrecorded \(possible user\):\s+A mine\.txt \(staged\)/);
		expect(grouped).not.toMatch(/overlap:|~ function|Verification:/);
		expect(await repo.diffText({ cached: true })).toBe(index);
		expect(await repo.headSha()).toBe(head);
		expect(await journal.read()).toEqual(records);
		expect(await Bun.file(file("over.txt")).text()).toBe("unrecorded replacement\n");
	});

	it("counts creation and deletion without newline sentinels and keeps unknown work separate from timing hints", async () => {
		await using dir = await TempDir.create("@changes-provenance-");
		const { file, tool, edit, journal } = await workspace(dir, { "gone.ts": "export function removed() {}\n" });
		await edit("Worker", "gone.ts", null);
		await edit("Peer", "new.ts", 'export function added() { return "PRIVATE_VALUE"; }\n');
		await Bun.write(file("mixed.txt"), "already there\n");
		await edit("Worker", "mixed.txt", "already there\nnew line\n");
		await Bun.write(file("generated.ts"), 'export const result = "PRIVATE_LITERAL";\n');
		const { mtimeMs } = await fs.stat(file("generated.ts"));
		journal.recordCall({
			agent: "Worker",
			tool: "bash",
			start: mtimeMs - 10,
			end: mtimeMs + 10,
			label: "echo PRIVATE_COMMAND",
		});
		await Bun.write(file("secrets.ts"), "export function PRIVATE_SYMBOL() {}\n");
		await Bun.write(file(".env"), "KEY=PRIVATE_ENV\n");
		await Bun.write(dir.join("external.ts"), "export function PRIVATE_EXTERNAL() {}\n");
		await fs.link(dir.join("external.ts"), file("linked.ts"));
		await Bun.write(file("binary.bin"), new Uint8Array([0, 1, 2]));
		const result = await tool.execute("private", { scope: "workspace", include: ["symbols", "conflicts"] });
		const report = text(result);
		expect(report).toMatch(/D gone\.ts[^\n]*\n +:1 \+0 -1 Worker/);
		expect(report).toMatch(/A new\.ts.*Peer\/write\s+:1 \+1 -0 Peer/);
		expect(report).toContain("- function removed gone.ts:1");
		expect(report).toContain("+ function added new.ts:1");
		expect(report).toContain("pre-existing (possible user)");
		expect(report).toMatch(/generated\.ts; timing only: Worker\/bash\s+:1 \+1 -0 unrecorded/);
		expect(report).toMatch(/Partial: .*skipped/);
		expect(report).toMatch(/binary\.bin[^\n]*\n +whole content; no line attribution/);
		expect(JSON.stringify(result)).not.toMatch(/PRIVATE_|secrets\.ts|linked\.ts|\.env|echo /);
	});

	it("reports missing, incomplete, current and stale evidence without claiming broader coverage", async () => {
		await using dir = await TempDir.create("@changes-verification-");
		const { file, tool, session, edit } = await workspace(dir);
		await edit("Worker", "a.ts", "export const a = 1;\n");
		await edit("Peer", "b.ts", "export const b = 2;\n");
		const inspect = async () => text(await tool.execute("check", { include: ["verification"] }));
		expect(await inspect()).toContain("Verification: missing");
		const run = {
			revision: (await sourceGraph(session)).revision,
			paths: ["a.ts"],
			selection: "a".repeat(64),
			agent: "Peer",
			passed: true,
			at: Date.now(),
			diagnostics: [],
		};
		await writeVerification(session, run);
		expect(await inspect()).toMatch(/Verification: incomplete; .*missing 1\/2 changed inputs: b\.ts/);
		await writeVerification(session, { ...run, paths: ["a.ts", "b.ts"], passed: false });
		expect(await inspect()).toContain("Verification: current; prior run failed by Peer");
		await Bun.write(file("unrelated.ts"), "export {};\n");
		expect(await inspect()).toContain("Verification: stale; prior run failed by Peer");
	});

	it("uses recursive approval and refuses nested cwd and ACP even without optional evidence", async () => {
		await using dir = await TempDir.create("@changes-scope-");
		const { file, tool, session } = await workspace(dir);
		await Bun.write(file("child/visible.ts"), "export {};\n");
		const restrictions = { restrictedFolders: [file("child")], cwd: session.cwd };
		expect(resolveApproval(tool, {}, "yolo", {}, undefined, restrictions).policy).toBe("prompt");
		const nested = new ChangesTool({ ...session, cwd: file("child") });
		await expect(nested.execute("nested", { scope: "workspace", include: [] })).rejects.toThrow(/repository root/);
		session.getClientBridge = () => ({ capabilities: { readTextFile: true }, readTextFile: async () => "buffer" });
		await expect(tool.execute("bridge", { include: [] })).rejects.toThrow(/ACP/);
	});

	it("marks omissions within the token bound and never attributes a workspace without a journal", async () => {
		await using dir = await TempDir.create("@changes-budget-");
		const { file, session, tool } = await workspace(dir);
		session.getArtifactsDir = () => null;
		for (let i = 0; i < 12; i++) await Bun.write(file(`file${i}.txt`), "unrecorded\n");
		const report = text(await tool.execute("budget", { scope: "workspace", include: [], budget: 100 }));
		expect(countTokens(report)).toBeLessThanOrEqual(100);
		expect(report).toContain("No session journal");
		expect(report).toContain("unrecorded (possible user)");
		expect(report).toContain("Partial: token budget");
	});
});
