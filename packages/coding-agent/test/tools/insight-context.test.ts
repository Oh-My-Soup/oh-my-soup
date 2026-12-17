import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import type { ToolResultMessage } from "@oh-my-soup/pi-ai";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { getEditStore } from "@oh-my-soup/pi-coding-agent/edit/store";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { restrictedFolderReason } from "@oh-my-soup/pi-coding-agent/tools/approval";
import { GrepTool } from "@oh-my-soup/pi-coding-agent/tools/grep";
import { ContextTool } from "@oh-my-soup/pi-coding-agent/tools/insight/incremental";
import { visibleLines } from "@oh-my-soup/pi-coding-agent/tools/insight/visible";
import { ReadTool } from "@oh-my-soup/pi-coding-agent/tools/read";
import { dispatchXdevTool } from "@oh-my-soup/pi-coding-agent/tools/xdev";
import { computeFileHash } from "@oh-my-soup/pi-coding-agent/tools/hashline-format";
import { ToolError } from "@oh-my-soup/pi-coding-agent/tools/tool-errors";
import { removeSyncWithRetries } from "@oh-my-soup/pi-utils";
import { SYMLINKS_USABLE } from "../helpers/symlink-support";

function text(result: AgentToolResult): string {
	return result.content.find(block => block.type === "text")!.text;
}

describe("incremental workspace context", () => {
	const file = "src/values.ts";
	const source = "first\nalpha\nbeta\nlast\ntail\n";
	let root: string;
	let absolute: string;
	let session: ToolSession;
	let tool: ContextTool;
	let messages: ToolResultMessage[];

	beforeEach(() => {
		root = fs.mkdtempSync(path.join(os.tmpdir(), "oms-context-"));
		const cwd = path.join(root, "workspace");
		absolute = path.join(cwd, file);
		fs.mkdirSync(path.dirname(absolute), { recursive: true });
		fs.writeFileSync(absolute, source);
		messages = [];
		session = {
			cwd,
			hasUI: false,
			getSessionFile: () => null,
			getSessionSpawns: () => "*",
			getContextMessages: () => messages,
			settings: Settings.isolated({ "edit.mode": "hashline" }),
		};
		tool = new ContextTool(session);
	});

	afterEach(() => removeSyncWithRetries(root));

	function remember(toolName: string, result: AgentToolResult): string {
		messages.push({
			role: "toolResult",
			toolName,
			toolCallId: String(messages.length),
			content: result.content,
			details: result.details,
			isError: result.isError ?? false,
			timestamp: Date.now(),
		});
		return text(result);
	}

	it("reuses only live anchored results, including xd://context; compact references carry no rows", async () => {
		const { result, xdev } = await dispatchXdevTool(
			{
				tools: new Map([[tool.name, tool]]),
				mountedNames: new Set([tool.name]),
				builtInNames: new Set([tool.name]),
				isActive: () => false,
			},
			tool.name,
			JSON.stringify({ path: file }),
			"0",
		);
		const full = remember("write", { ...result, details: { xdev } });
		const tag = computeFileHash(source);
		expect(full).toBe(`[${file}#${tag}]\n1:first\n2:alpha\n3:beta\n4:last\n5:tail`);
		expect(getEditStore(session).seenLines(absolute, tag)?.sort()).toEqual([1, 2, 3, 4, 5]);
		const compact = remember("context", await tool.execute("1", { path: file }));
		expect(compact).toContain(`[${file}#${tag}]`);
		expect(compact).toContain("Unchanged");
		expect(compact).not.toContain("alpha");
		expect(text(await tool.execute("2", { path: file, fresh: true }))).toBe(full);
		messages[0].prunedAt = Date.now();
		expect(text(await tool.execute("3", { path: file }))).toBe(full);
		messages = messages.slice(1);
		expect(text(await tool.execute("4", { path: file }))).toBe(full);
	});

	it("aligns unchanged rows across replacements, insertion and deletion without replaying the shifted tail", async () => {
		remember("read", await new ReadTool(session).execute("0", { path: `${file}:1-5` }));
		fs.writeFileSync(absolute, "first\nreplaced\nbeta\nextra\nlast\ntail\n");
		const added = remember("context", await tool.execute("1", { path: file }));
		expect(added).toContain("2:replaced");
		expect(added).toContain("4:extra");
		expect(added).not.toContain("tail");
		fs.writeFileSync(absolute, "first\nreplaced\nbeta\nlast\ntail\n");
		const deleted = remember("context", await tool.execute("2", { path: file }));
		expect(deleted).toContain("Deleted old lines: 4 → before 4");
		expect(deleted).toContain("4:last");
		expect(deleted).not.toContain("tail");
		expect(text(await tool.execute("3", { path: file }))).toContain("Unchanged");
		fs.writeFileSync(absolute, "");
		const empty = text(await tool.execute("4", { path: file }));
		expect(empty).toContain("Deleted old lines: 1-5 → EOF");
		expect(empty).toContain("Empty file");
	});

	it.each([
		["hello", "hello\n", "Added final newline at EOF."],
		["hello\n", "hello", "Removed final newline at EOF."],
	])("reports only the changed terminator for %j → %j", async (before, after, notice) => {
		fs.writeFileSync(absolute, before);
		remember("context", await tool.execute("0", { path: file }));
		fs.writeFileSync(absolute, after);
		const delta = remember("context", await tool.execute("1", { path: file }));
		expect(delta).toBe(`[${file}#${computeFileHash(after)}]\nChanged since #${computeFileHash(before)}.\n${notice}`);
		expect(text(await tool.execute("2", { path: file }))).toContain("Unchanged; lines 1-1 already visible.");
	});

	it("distinguishes empty files, addressable blanks and the trailing terminator", async () => {
		fs.writeFileSync(absolute, "");
		remember("context", await tool.execute("0", { path: file }));
		fs.writeFileSync(absolute, "\n");
		const blank = remember("context", await tool.execute("1", { path: file }));
		expect(blank).toEndWith("Added final newline at EOF.\n1:");
		expect(blank).not.toContain("Deleted old lines");
		fs.writeFileSync(absolute, "");
		const empty = remember("context", await tool.execute("2", { path: file }));
		expect(empty).toEndWith("Removed final newline at EOF.\nDeleted old lines: 1 → EOF\nEmpty file.");
	});

	it("adds and deletes only real trailing blank rows", async () => {
		fs.writeFileSync(absolute, "hello");
		remember("context", await tool.execute("0", { path: file }));
		fs.writeFileSync(absolute, "hello\n\n\n");
		const added = remember("context", await tool.execute("1", { path: file }));
		expect(added).toEndWith("Added final newline at EOF.\n2:\n3:");
		fs.writeFileSync(absolute, "hello\n");
		const deleted = remember("context", await tool.execute("2", { path: file }));
		expect(deleted).toEndWith("Deleted old lines: 2-3 → EOF\n1:hello");
		expect(deleted).not.toContain("final newline");
	});

	it("merges adjacent hits and only expands new parts of overlapping searches", async () => {
		const initial = remember("context", await tool.execute("0", { path: file, pattern: "alpha|beta" }));
		expect(initial.split("\n").filter(row => /^\d+:/.test(row))).toEqual(["1:first", "2:alpha", "3:beta", "4:last"]);
		const next = remember("context", await tool.execute("1", { path: file, pattern: "last" }));
		expect(next).toContain("Matches: 4");
		expect(next).toContain("5:tail");
		expect(next).not.toContain("4:last");
		expect(text(await tool.execute("2", { path: file, pattern: "last" }))).toContain("already visible");
		messages.shift();
		expect(text(await tool.execute("3", { path: file, pattern: "last" }))).toContain("3:beta\n4:last");
	});

	it("recovers grouped grep paths, not unrelated, stale or raw text", async () => {
		fs.writeFileSync(path.join(session.cwd, "src/other.ts"), "alpha\n");
		const grep = new GrepTool(session, { context: 0 });
		remember("grep", await grep.execute("0", { path: "src", pattern: "alpha" }));
		const visible = visibleLines(session);
		expect(visible(file, 2, "alpha")).toBe(true);
		expect(visible(file, 2, "ALPHA")).toBe(false);
		expect(visible("values.ts", 2, "alpha")).toBe(false);
		messages[0].toolName = "write";
		expect(visibleLines(session)(file, 2, "alpha")).toBe(false);
		fs.writeFileSync(path.join(session.cwd, "copy.txt"), `[${file}#ABCD]\n2:alpha\n`);
		remember("read", await new ReadTool(session).execute("1", { path: "copy.txt:raw" }));
		expect(visibleLines(session)(file, 2, "alpha")).toBe(false);
	});

	it("limits output to complete rows and leaves the next page unseen", async () => {
		fs.writeFileSync(absolute, `${"row\n".repeat(200)}next\n`);
		const page = remember("context", await tool.execute("0", { path: file }));
		expect(page).toContain(`read ${file}:201-`);
		expect(page).not.toContain("201:next");
		expect(text(await tool.execute("1", { path: file }))).toEndWith("201:next");
	});

	it("uses file approval for searches and refuses directories or escaping paths", async () => {
		const restrictions = { cwd: session.cwd, restrictedFolders: ["src"] };
		expect(restrictedFolderReason(tool, { path: file, pattern: "x" }, restrictions)).toContain("Restricted folder");
		await expect(tool.execute("0", { path: "src" })).rejects.toBeInstanceOf(ToolError);
		await expect(tool.execute("1", { path: "../outside" })).rejects.toBeInstanceOf(ToolError);
	});

	it.skipIf(!SYMLINKS_USABLE)("rejects a regular file reached through an escaping link", async () => {
		const outside = path.join(root, "outside");
		fs.writeFileSync(outside, "private");
		fs.symlinkSync(outside, path.join(session.cwd, "link"), "file");
		await expect(tool.execute("0", { path: "link" })).rejects.toBeInstanceOf(ToolError);
	});
});
