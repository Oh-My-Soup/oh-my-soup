import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { singleLine } from "@oh-my-soup/pi-tui/utils";
import { GAP, isPseudoActor, PRE, TAIL, UNRECORDED } from "../../commit/selective/attribution";
import { countOps, createDraft, type DraftChange } from "../../commit/selective/draft";
import { ChangeJournal } from "../../commit/selective/journal";
import { normalizeToLF, stripBom } from "../../edit/normalize";
import changesDescription from "../../prompts/tools/changes.md" with { type: "text" };
import { MAIN_AGENT_ID } from "../../registry/agent-registry";
import type { ToolSession } from "..";
import { approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import { getReadTextFileBridge } from "../read-summary";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { changedSymbols } from "./change-symbols";
import { readVerification } from "./evidence";
import { safeSourcePath, sourceGraph } from "./graph";
import { fit } from "./impact";

const changesSchema = type({
	"scope?": type("'session' | 'workspace'").describe("Session-edited files (default) or all worktree changes"),
	"group?": type("'agent' | 'file'").describe("Group hunk counts by file (default) or actor"),
	"include?": type("('symbols' | 'conflicts' | 'verification')[]").describe(
		"Extra evidence (default all; [] for counts and provenance only)",
	),
	"budget?": type("number.integer >= 1").describe("Output tokens (default 1600, capped at 8192)"),
	"+": "reject",
});

function actor(id: string): string {
	switch (id) {
		case PRE:
			return "pre-existing (possible user)";
		case GAP:
			return "unrecorded between edits (possible user)";
		case TAIL:
			return "unrecorded after edits (possible user)";
		case UNRECORDED:
			return "unrecorded (possible user)";
		default:
			return /^[\w.-]+$/.test(id) ? id : "unknown actor";
	}
}

/** Tool names only. Call labels, commands and edit snapshots are private. */
function provenance(file: DraftChange): string {
	const tools = new Set<string>();
	for (const { agent, tool } of file.records) {
		tools.add(`${actor(agent)}/${["edit", "write", "ast_edit", "task"].includes(tool) ? tool : "other"}`);
	}
	const notes: string[] = [];
	if (tools.size) notes.push(`journal: ${[...tools].join(", ")}`);
	if (file.hint) {
		const { agent, tool } = file.hint;
		notes.push(`timing only: ${actor(agent)}/${tool === "bash" || tool === "eval" ? tool : "other"}`);
	}
	return notes.length ? `; ${notes.join("; ")}` : "";
}

interface HunkCount {
	line: number;
	added: number;
	removed: number;
	hint?: string;
}

interface FileReport {
	file: DraftChange;
	counts: Map<string, HunkCount[]>;
	conflicts: string[];
}

function summarize(file: DraftChange, conflicts: boolean): FileReport {
	const counts = new Map<string, HunkCount[]>();
	const notes: string[] = [];
	const { attribution } = file;
	if (!attribution) {
		counts.set(UNRECORDED, []);
		return { file, counts, conflicts: notes };
	}
	for (const hunk of attribution.hunks) {
		const line = hunk.workStart + 1;
		const units = Map.groupBy(hunk.ops, op => op.by);
		if (conflicts && units.size > 1) {
			notes.push(`shared hunk :${line}: ${[...units.keys()].map(actor).join(", ")}`);
		}
		for (const [id, ops] of units) {
			const unit = { line, ...countOps(file, ops), hint: ops[0].hint };
			const list = counts.get(id);
			if (list) list.push(unit);
			else counts.set(id, [unit]);
		}
	}
	if (conflicts) {
		// Tombstones preserve edits over other actors even when no replacement line survives.
		const overlaps = new Set<string>();
		for (const { head, by, deletedBy } of attribution.items) {
			if (head !== undefined || !deletedBy || by === deletedBy) continue;
			if (isPseudoActor(by) && isPseudoActor(deletedBy)) continue;
			overlaps.add(`${actor(deletedBy)} over ${actor(by)}`);
		}
		for (const overlap of overlaps) notes.push(`overlap: ${overlap}`);
		if (!notes.length && counts.size > 1) notes.push("same file only; separate hunks");
	}
	return { file, counts, conflicts: notes };
}

/** Prior verify inputs, not proof of test coverage. Never echo diagnostics or selection commands. */
async function verification(
	session: ToolSession,
	files: readonly DraftChange[],
	skipped: number,
	signal?: AbortSignal,
): Promise<string> {
	const graph = await sourceGraph(session, signal);
	const evidence = await readVerification(session, graph.revision);
	throwIfAborted(signal);
	if (!evidence) return "Verification: missing; no prior run recorded";
	const selected = new Set(evidence.paths);
	const missing: string[] = [];
	for (const file of files) {
		const source = graph.files.get(file.path);
		if (
			!selected.has(file.path) ||
			!source ||
			file.work === null ||
			normalizeToLF(stripBom(file.work).text) !== source.text
		) {
			missing.push(singleLine(file.path));
		}
	}
	const gaps: string[] = [];
	if (graph.revisionIncomplete) gaps.push("partial source revision");
	if (skipped) gaps.push(`${skipped} skipped`);
	if (missing.length) {
		const names = missing.slice(0, 3).join(", ");
		gaps.push(`missing ${missing.length}/${files.length} changed inputs: ${names}${missing.length > 3 ? ", …" : ""}`);
	}
	const stale = graph.revision !== evidence.revision;
	const status = [stale && "stale", gaps.length && "incomplete"].filter(Boolean).join(", ") || "current";
	const result = evidence.passed ? "passed" : "failed";
	const prior = `prior run ${result} by ${actor(evidence.agent)} @${evidence.revision.slice(0, 12)}`;
	return `Verification: ${status}; ${prior}${gaps.length ? `; ${gaps.join("; ")}` : ""}`;
}

function* fileRows(report: FileReport, staged: boolean, symbols: boolean, group?: string): Generator<string> {
	const { file, counts, conflicts } = report;
	const change = file.headMode === null ? "A" : file.mode === null ? "D" : "M";
	const mode = file.headMode && file.mode && file.headMode !== file.mode ? ` mode ${file.headMode}→${file.mode}` : "";
	const path = singleLine(file.path);
	yield `${change} ${path}${mode}${staged ? " (staged)" : ""}${provenance(file)}`;
	if (file.whole) yield `  whole ${file.whole}; no line attribution; possible user work`;
	for (const [id, hunks] of counts) {
		if (group !== undefined && id !== group) continue;
		for (const { line, added, removed, hint } of hunks) {
			const timing = hint && !file.hint ? `; timing only: ${actor(hint)}/bash or eval` : "";
			yield `  :${line} +${added} -${removed}${group === undefined ? ` ${actor(id)}` : ""}${timing}`;
		}
	}
	// Symbols and overlaps describe the whole file, not one actor's share.
	if (group !== undefined && group !== counts.keys().next().value) return;
	for (const conflict of conflicts) yield `  ${conflict}`;
	if (symbols && file.attribution) {
		for (const symbol of changedSymbols(file)) yield `  ${singleLine(symbol)}`;
	}
}

export class ChangesTool implements AgentTool<typeof changesSchema> {
	readonly name = "changes";
	readonly label = "Changes";
	readonly approval = "read" as const;
	readonly loadMode = "discoverable";
	readonly strict = true;
	readonly approvalCacheTargets = () => [approvalTreeSearchKey(approvalDirectoryKey(this.session.cwd))];
	readonly summary = "Inspect uncommitted changes by agent or file, overlapping edits and verification freshness";
	readonly description = changesDescription.trim();
	readonly parameters = changesSchema;

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof changesSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		const {
			scope = "session",
			group = "file",
			include = ["symbols", "conflicts", "verification"],
			budget = 1600,
		} = params;
		if (!Number.isSafeInteger(budget) || budget < 1) throw new ToolError("budget must be a positive integer");
		const { session } = this;
		if (getReadTextFileBridge(session)) {
			throw new ToolError("Change inspection cannot use disk snapshots when ACP manages file reads.");
		}
		const dir = session.getArtifactsDir?.();
		const draft = await createDraft({
			cwd: session.cwd,
			journal: dir ? ChangeJournal.at(dir) : null,
			caller: session.getAgentId?.() ?? MAIN_AGENT_ID,
			agents: "*",
			inspectOnly: safeSourcePath,
			signal,
		});
		throwIfAborted(signal);
		const all = draft.inspect();
		const files = scope === "workspace" ? all : all.filter(file => file.editors.length > 0);
		const staged = new Set(draft.staged);
		const skipped = draft.skipped.length;
		const verify =
			include.includes("verification") && files.length
				? await verification(session, files, skipped, signal)
				: undefined;
		const symbols = include.includes("symbols");
		const conflicts = include.includes("conflicts");
		function* rows(): Generator<string> {
			yield `${scope}: ${files.length} changed files vs HEAD (caller: ${actor(draft.caller)})`;
			if (!dir) yield "No session journal; ownership unavailable.";
			if (all.length > files.length) {
				yield `${all.length - files.length} unrecorded files outside session; use scope:workspace`;
			}
			if (skipped) yield `Partial: ${skipped} restricted or unsupported paths skipped`;
			if (verify) yield verify;
			const groups = new Map<string, FileReport[]>();
			for (const file of files) {
				throwIfAborted(signal);
				const report = summarize(file, conflicts);
				if (group === "file") {
					yield* fileRows(report, staged.has(file.path), symbols);
					continue;
				}
				for (const id of report.counts.keys()) {
					const list = groups.get(id);
					if (list) list.push(report);
					else groups.set(id, [report]);
				}
			}
			for (const [id, reports] of groups) {
				yield `${isPseudoActor(id) ? "" : "agent "}${actor(id)}:`;
				for (const report of reports) {
					throwIfAborted(signal);
					yield* fileRows(report, staged.has(report.file.path), symbols, id);
				}
			}
		}
		return toolResult()
			.text(fit(rows(), Math.min(budget, 8192)))
			.done();
	}
}
