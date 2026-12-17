import * as fs from "node:fs/promises";
import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { diffLineRuns, search } from "@oh-my-soup/pi-natives";
import { countNewlines, isRecord, untilAborted } from "@oh-my-soup/pi-utils";
import { normalizeToLF, stripBom } from "../../edit/normalize";
import { getEditStore, NO_FULL_LINE } from "../../edit/store";
import contextDescription from "../../prompts/tools/context.md" with { type: "text" };
import type { ToolSession } from "..";
import { approvalCacheKeyForPath } from "../approval-cache";
import { resolveToCwd } from "../path-utils";
import { formatNumberedLine, splitAddressableFileLines } from "../hashline-format";
import { SNAPSHOT_MAX_BYTES } from "../read";
import { formatReadHashlineHeader } from "../read-format";
import { MAX_SUMMARY_LINES, routeReadThroughBridge } from "../read-summary";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { visibleExcerpts } from "./visible";

const contextSchema = type({
	path: type("string").describe("One workspace file, no selectors"),
	"pattern?": type("string").describe("Case-sensitive line regex; includes one neighboring line on each side"),
	"fresh?": type("boolean").describe("Include already visible lines"),
});

const MAX_ROWS = 200;
const MAX_BYTES = 16 * 1024;
const MAX_MATCHES = 100;

function localPath(cwd: string, input: string): string {
	if (!input || input.includes("://") || /[\r\n\0]/.test(input)) throw new ToolError("Expected one local file path.");
	const absolute = path.resolve(resolveToCwd(input, cwd));
	const relative = path.relative(cwd, absolute);
	if (!relative || relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
		throw new ToolError("Expected a file inside the workspace.");
	}
	return absolute;
}

/**
 * The real path of `lexicalPath` when it resolves (through symlinks) to a regular file inside the real
 * workspace and fits the snapshot cap; otherwise the reason it cannot be read.
 */
async function resolveWorkspaceFile(
	cwd: string,
	lexicalPath: string,
): Promise<{ resolved: string } | { reason: string }> {
	let workspace: string;
	let resolved: string;
	try {
		[workspace, resolved] = await Promise.all([fs.realpath(cwd), fs.realpath(path.resolve(cwd, lexicalPath))]);
	} catch {
		return { reason: "local read path is unavailable" };
	}
	const relative = path.relative(workspace, resolved);
	if (!relative || relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
		return { reason: "local read target is unsafe" };
	}
	try {
		const stat = await fs.stat(resolved);
		if (!stat.isFile() || stat.size > SNAPSHOT_MAX_BYTES) return { reason: "local read target is unsafe" };
	} catch {
		return { reason: "local read path is unavailable" };
	}
	return { resolved };
}

async function readSource(session: ToolSession, absolute: string, signal?: AbortSignal): Promise<string> {
	const target = await resolveWorkspaceFile(session.cwd, absolute);
	if ("reason" in target) throw new ToolError(`${target.reason}; expected a regular workspace file up to 4 MiB.`);
	throwIfAborted(signal);
	// An editor's buffer is authoritative. Never fall through to disk on a denied bridge read.
	const bridge = routeReadThroughBridge(session, absolute);
	const raw = bridge ? await bridge : await Bun.file(target.resolved).text();
	throwIfAborted(signal);
	if (raw.includes("\0")) throw new ToolError("Expected a text file.");
	const text = normalizeToLF(stripBom(raw).text);
	if (Buffer.byteLength(text) > SNAPSHOT_MAX_BYTES || countNewlines(text) > MAX_SUMMARY_LINES) {
		throw new ToolError(`File exceeds 4 MiB or ${MAX_SUMMARY_LINES} newlines; use ranged read or grep.`);
	}
	return text;
}

/** A snapshot supplies alignment, never coverage. Re-check every surviving row against its visible text. */
function compareVisible(session: ToolSession, file: string, absolute: string, text: string, lines: string[]) {
	const versions = new Map<string, Map<number, string>>();
	let latest: string | undefined;
	for (const excerpt of visibleExcerpts(session, file)) {
		latest = excerpt.tag;
		const rows = versions.get(latest);
		if (!rows) versions.set(latest, excerpt.lines);
		else for (const [line, source] of excerpt.lines) rows.set(line, source);
	}
	const seen = new Set<number>();
	const changed = new Set<number>();
	const deletions: string[] = [];
	let since: string | undefined;
	let eofChange: string | undefined;
	// diffLineRuns preserves empty fields. Strip exactly one terminator on each side.
	const finalLF = text.endsWith("\n");
	const currentSource = finalLF ? text.slice(0, -1) : text;
	const store = getEditStore(session);
	for (const [tag, rows] of versions) {
		const previous = store.byHashText(absolute, tag);
		const oldNewlines = previous === null || previous === text ? 0 : countNewlines(previous);
		if (previous === null || previous === text || oldNewlines > MAX_SUMMARY_LINES) {
			for (const [n, source] of rows) if (lines[n - 1] === source) seen.add(n);
			continue;
		}
		const oldFinalLF = previous.endsWith("\n");
		if (tag === latest) {
			since = tag;
			if (oldFinalLF !== finalLF) {
				eofChange = finalLF ? "Added final newline at EOF." : "Removed final newline at EOF.";
			}
		}
		// "".split("\n") would give an empty file a phantom blank row.
		if (!previous || !text) {
			if (tag === latest) {
				if (previous) {
					const count = oldNewlines + (oldFinalLF ? 0 : 1);
					deletions.push(`${count === 1 ? "1" : `1-${count}`} → EOF`);
				} else {
					for (let n = 1; n <= lines.length; n++) changed.add(n);
				}
			}
			continue;
		}
		let old = 1;
		let current = 1;
		const oldSource = oldFinalLF ? previous.slice(0, -1) : previous;
		for (const run of diffLineRuns(oldSource, currentSource)) {
			if (run.removed) {
				if (tag === latest) {
					const removed = run.count === 1 ? String(old) : `${old}-${old + run.count - 1}`;
					deletions.push(`${removed} → ${current > lines.length ? "EOF" : `before ${current}`}`);
					if (lines.length) changed.add(Math.min(current, lines.length));
				}
				old += run.count;
			} else if (run.added) {
				if (tag === latest) for (let i = 0; i < run.count; i++) changed.add(current + i);
				current += run.count;
			} else {
				for (let i = 0; i < run.count; i++) {
					if (rows.get(old + i) === lines[current + i - 1]) seen.add(current + i);
				}
				old += run.count;
				current += run.count;
			}
		}
	}
	return { seen, changed, deletions, since, eofChange };
}

export class ContextTool implements AgentTool<typeof contextSchema> {
	readonly name = "context";
	readonly label = "Context";
	readonly approval = "read" as const;
	readonly loadMode = "discoverable";
	readonly summary = "Refresh a file or search without repeating visible source";
	readonly description = contextDescription.trim();
	readonly parameters = contextSchema;
	readonly strict = true;
	readonly approvalCacheTargets = (args: unknown): readonly string[] | undefined => {
		if (!isRecord(args) || typeof args.path !== "string") return undefined;
		return [approvalCacheKeyForPath(localPath(this.session.cwd, args.path))];
	};

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, args: typeof contextSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		return untilAborted(signal, async () => {
			throwIfAborted(signal);
			const absolute = localPath(this.session.cwd, args.path);
			const file = path.relative(this.session.cwd, absolute).replaceAll(path.sep, "/");
			const text = await readSource(this.session, absolute, signal);
			const lines = splitAddressableFileLines(text);
			const notices: string[] = [];
			let selection: Set<number> | undefined;
			if (args.pattern !== undefined) {
				if (!args.pattern.trim()) throw new ToolError("Pattern must not be empty");
				const result = search(text, { pattern: args.pattern, maxCount: MAX_MATCHES + 1, maxColumns: 1 });
				if (result.error) throw new ToolError(result.error);
				const matches = result.matches.slice(0, MAX_MATCHES).map(match => match.lineNumber);
				notices.push(matches.length ? `Matches: ${matches.join(",")}` : "No matches.");
				if (result.matches.length > MAX_MATCHES) notices.push(`First ${MAX_MATCHES} matches; narrow pattern.`);
				selection = new Set();
				for (const line of matches) {
					for (let n = Math.max(1, line - 1); n <= Math.min(lines.length, line + 1); n++) selection.add(n);
				}
			}
			const delta = args.fresh ? undefined : compareVisible(this.session, file, absolute, text, lines);
			if (delta?.since) {
				notices.push(`Changed since #${delta.since}.`);
				if (delta.eofChange) notices.push(delta.eofChange);
				const removed = delta.deletions;
				if (removed.length) {
					const more = removed.length > 20 ? `; +${removed.length - 20} more` : "";
					notices.push(`Deleted old lines: ${removed.slice(0, 20).join("; ")}${more}`);
				}
			}
			const shown: number[] = [];
			let bytes = 0;
			let omitted: number | undefined;
			const include = (n: number) => {
				const cost = Buffer.byteLength(lines[n - 1]) + String(n).length + 2;
				if (shown.length >= MAX_ROWS || bytes + cost > MAX_BYTES) {
					omitted ??= n;
					return;
				}
				bytes += cost;
				shown.push(n);
			};
			// Give changes priority over previously unread pages, then restore source order.
			if (delta) {
				for (const n of delta.changed) {
					if (!selection || selection.has(n)) include(n);
				}
			}
			for (let n = 1; n <= lines.length; n++) {
				if (selection && !selection.has(n)) continue;
				if (!delta?.seen.has(n) && !delta?.changed.has(n)) include(n);
			}
			if (omitted) notices.push(`Output capped; use read ${file}:${omitted}- or narrow pattern.`);
			else if (!lines.length) notices.push("Empty file.");
			else if (!shown.length && selection?.size !== 0 && (selection || !delta?.since)) {
				notices.push(
					selection ? "Matches already visible." : `Unchanged; lines 1-${lines.length} already visible.`,
				);
			}
			if (delta?.changed.size) shown.sort((a, b) => a - b);
			const body: string[] = [];
			let last = 0;
			for (const n of shown) {
				if (last && n !== last + 1) body.push("…");
				body.push(formatNumberedLine(n, lines[n - 1]));
				last = n;
			}
			throwIfAborted(signal);
			const tag = getEditStore(this.session).recordSnapshot(absolute, text, shown.length ? shown : [NO_FULL_LINE]);
			const header = formatReadHashlineHeader(file, tag);
			return toolResult()
				.text([header, ...notices, ...body].join("\n"))
				.done();
		});
	}
}
