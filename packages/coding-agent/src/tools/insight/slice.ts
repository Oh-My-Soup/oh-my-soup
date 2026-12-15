import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { countTokens } from "@oh-my-soup/pi-natives";
import {
	computeFileHash,
	formatNumberedLine,
	splitAddressableFileLines,
} from "@oh-my-soup/pi-tui/tools/hashline-format";
import { ToolError } from "@oh-my-soup/pi-tui/tools/tool-errors";
import { prompt, untilAborted } from "@oh-my-soup/pi-utils";
import { getEditStore } from "../../edit/store";
import sliceDescription from "../../prompts/tools/slice.md" with { type: "text" };
import type { ToolSession } from "..";
import { approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import { formatReadHashlineHeader } from "../read-format";
import { toolResult } from "../tool-result";
import { type SourceFile, type SourceGraph, sourceGraph } from "./graph";
import { references } from "./references";
import { type Declaration, dependencies, resolveTarget } from "./symbols";
import { visibleLines } from "./visible";

const categories = ["types", "constants", "dependencies", "callers"] as const;
const sliceSchema = type({
	target: type("string").describe("symbol name or workspace-relative file path"),
	"file?": type("string").describe("defining file for an ambiguous symbol"),
	"line?": type("number.integer >= 1").describe("1-based declaration line"),
	"depth?": type("number.integer >= 0").describe("dependency hops (default 1)"),
	"budget?": type("number.integer >= 1").describe(
		"output tokens including anchors and notices (default 3000, capped at 16000)",
	),
	"include?": type
		.enumerated(...categories)
		.array()
		.describe("context beyond the target (default all; [] for target only)"),
	"fresh?": type("boolean").describe("repeat dependency bodies still visible in context"),
	"inspect?": type("boolean").describe("prioritize signature, selected ranges, types and caller evidence"),
	"ranges?": type("string[]").describe("inspect: workspace path:start-end, 1-based inclusive"),
	"callers?": type("string[]").describe("inspect: restrict caller evidence to these workspace files; [] disables"),
});

type SliceParams = typeof sliceSchema.infer;

interface Excerpt {
	file: SourceFile;
	start: number;
	end: number;
	label?: string;
	callers?: Map<number, string>;
}

function selector({ file, start, end }: Excerpt): string {
	return `${file.path}:${start}-${end}`;
}

function selectedFile(graph: SourceGraph, value: string): SourceFile {
	const file = graph.files.get(path.posix.normalize(value.replaceAll("\\", "/")));
	if (!file) throw new ToolError(`File not found in source graph: ${value}`);
	return file;
}

function selectedRange(graph: SourceGraph, value: string, lines: (file: SourceFile) => string[]): Excerpt {
	const match = /^([^:\r\n]+):([1-9]\d*)-([1-9]\d*)$/.exec(value);
	if (!match) throw new ToolError(`Invalid range ${value}; expected path:start-end (1-based inclusive).`);
	const file = selectedFile(graph, match[1]);
	const start = Number(match[2]);
	const end = Number(match[3]);
	const length = lines(file).length;
	if (end < start || end > length) throw new ToolError(`Invalid range ${value}; ${file.path} has ${length} lines.`);
	return { file, start, end, label: "range" };
}

function isType(decl: Declaration, inspect?: boolean): boolean {
	return decl.kind === "type" || (!!inspect && decl.kind === "class");
}

function collectDependencies(
	graph: SourceGraph,
	target: Declaration,
	params: SliceParams,
	gaps: string[],
	signal?: AbortSignal,
): Declaration[] {
	const include = params.include ?? categories;
	if (!include.some(kind => kind !== "callers")) return [];
	// A weakly cached module can be re-indexed; multiple bindings can also share one span.
	const key = (dep: Declaration) => `${selector(dep)}:${dep.name}`;
	const seen = new Set([key(target)]);
	const selected: Declaration[] = [];
	let frontier = [target];
	for (let hop = 0; hop < (params.depth ?? 1) && frontier.length; hop++) {
		const next: Declaration[] = [];
		for (const source of frontier) {
			signal?.throwIfAborted();
			for (const dep of dependencies(graph, source)) {
				const id = key(dep);
				if (seen.has(id)) continue;
				// Bound work even when the requested category is sparse in a dense graph.
				if (seen.size >= 256) {
					gaps.push(`dependency traversal capped; read ${selector(dep)}`);
					return selected;
				}
				seen.add(id);
				next.push(dep);
				const kind = isType(dep, params.inspect) ? "types" : dep.kind === "constant" ? "constants" : "dependencies";
				if (include.includes(kind)) selected.push(dep);
			}
		}
		frontier = next;
	}
	return selected;
}

interface SourceRow {
	text: string;
	index: number;
	line: number;
	cost: number;
}

/** Preserve a usable read selector before spending space on additional ranges or diagnostics. */
function footer(excerpts: Excerpt[], first: SourceRow | undefined, gaps: string[], allowance: number): string {
	let text = "";
	if (first) {
		const excerpt = excerpts[first.index];
		text = `read ${excerpt.file.path}:${first.line}-${excerpt.end}`;
		let index = first.index + 1;
		for (; index < excerpts.length; index++) {
			const next = `${text} ${selector(excerpts[index])}`;
			if (countTokens(next) > allowance) break;
			text = next;
		}
		if (index < excerpts.length) text += ` +${excerpts.length - index} more`;
	}
	if (gaps.length) {
		const prefix = `${text}${text ? "\n" : ""}gaps: `;
		let detail = "";
		let omitted = gaps.length;
		for (const gap of gaps) {
			const next = detail ? `${detail}; ${gap}` : gap;
			if (countTokens(prefix + next) > allowance) break;
			detail = next;
			omitted--;
		}
		text = prefix + (detail || String(gaps.length));
		if (detail && omitted) text += ` +${omitted} more`;
	}
	return text;
}

function renderSlice(
	session: ToolSession,
	excerpts: Excerpt[],
	lines: (file: SourceFile) => string[],
	gaps: string[],
	budget: number,
	signal?: AbortSignal,
	signature?: string,
): string {
	const headers = new Map<SourceFile, string>();
	const seen = new Map<SourceFile, Set<number>>();
	const rows: SourceRow[] = [];
	let remaining = budget - (signature ? countTokens(`${signature}\n`) : 0);
	let keep = 0;
	let previousFile: SourceFile | undefined;
	// Keep the first over-budget row as a cursor, never as a partial source line.
	outer: for (const [index, excerpt] of excerpts.entries()) {
		signal?.throwIfAborted();
		const { file, start, end, label } = excerpt;
		const source = lines(file);
		if (start > source.length) {
			gaps.push(`missing source ${selector(excerpt)}`);
			continue;
		}
		let covered = seen.get(file);
		if (!covered) {
			covered = new Set();
			seen.set(file, covered);
		}
		let first = true;
		for (let line = start; line <= end && line <= source.length; line++) {
			if (covered.has(line)) continue;
			covered.add(line);
			let text = formatNumberedLine(line, source[line - 1]);
			const caller = excerpt.callers?.get(line);
			if (caller) text = `${caller}\n${text}`;
			if (first) {
				if (file !== previousFile) {
					let header = headers.get(file);
					if (!header) {
						header = formatReadHashlineHeader(file.path, computeFileHash(file.text));
						headers.set(file, header);
					}
					text = `${header}\n${text}`;
					previousFile = file;
				}
				if (label) text = `${label}\n${text}`;
				first = false;
			}
			const cost = countTokens(rows.length ? `\n${text}` : text);
			rows.push({ text, index, line, cost });
			if (cost > remaining) break outer;
			remaining -= cost;
			keep++;
		}
	}
	let text: string;
	for (;;) {
		const allowance = Math.min(256, Math.max(remaining, Math.floor(budget / 4)));
		const tail = footer(excerpts, rows[keep], gaps, allowance);
		const parts: string[] = signature ? [signature] : [];
		for (let i = 0; i < keep; i++) parts.push(rows[i].text);
		if (tail) parts.push(tail);
		text = parts.join("\n");
		// Count the actual joined string: token boundaries can change across rows.
		const excess = countTokens(text) - budget;
		if (excess <= 0) break;
		if (!keep) {
			const read = `read ${selector(excerpts[0])}`;
			return countTokens(read) <= budget ? read : "…";
		}
		const needed = remaining + excess;
		while (keep && remaining < needed) remaining += rows[--keep].cost;
	}

	// Only rows that survived packing authorize edits; the tag always covers the whole file.
	for (let i = keep; i < rows.length; i++) {
		const row = rows[i];
		seen.get(excerpts[row.index].file)?.delete(row.line);
	}
	const store = getEditStore(session);
	for (const [file, numbers] of seen) {
		if (numbers.size) store.recordSnapshot(path.resolve(session.cwd, file.path), file.text, [...numbers]);
	}
	return text;
}

export class SliceTool implements AgentTool<typeof sliceSchema> {
	readonly name = "slice";
	readonly approval = "read" as const;
	readonly approvalCacheTargets = (): readonly string[] => [
		approvalTreeSearchKey(approvalDirectoryKey(this.session.cwd)),
	];
	readonly label = "Slice";
	readonly loadMode = "discoverable";
	readonly summary = "Read an editable implementation with its dependencies and caller evidence";
	readonly description = prompt.render(sliceDescription);
	readonly parameters = sliceSchema;
	readonly strict = true;

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: SliceParams, signal?: AbortSignal): Promise<AgentToolResult> {
		return untilAborted(signal, async () => {
			const budget = Math.min(params.budget ?? 3000, 16000);
			if (!Number.isInteger(budget) || budget < 1) throw new ToolError("budget must be a positive integer");
			if (!params.inspect && (params.ranges || params.callers)) {
				throw new ToolError("ranges and callers require inspect:true.");
			}
			const graph = await sourceGraph(this.session, signal);
			const target = resolveTarget(graph, params.target, params.file, params.line);
			const gaps = [...graph.gaps];
			const excerpts: Excerpt[] = [];
			const secondary: Excerpt[] = [];
			const bodies: Excerpt[] = [];
			const cache = new Map<SourceFile, string[]>();
			function lines(file: SourceFile): string[] {
				let source = cache.get(file);
				if (!source) {
					source = splitAddressableFileLines(file.text);
					cache.set(file, source);
				}
				return source;
			}
			const ranges = params.ranges?.map(value => selectedRange(graph, value, lines)) ?? [];
			const include = params.include ?? categories;
			const selected = params.callers && new Set(params.callers.map(value => selectedFile(graph, value).path));
			const callers = include.includes("callers") && selected?.size !== 0 ? selected : false;
			const types = params.inspect && include.includes("types") && params.depth !== 0;
			const evidence =
				callers !== false || (params.inspect && target.name)
					? await references(this.session, graph, target, signal, { inspect: params.inspect, types, callers })
					: undefined;
			let signature: string | undefined;
			let implementation: Excerpt | undefined;
			if (params.inspect && target.name) {
				const { file, start, end, signatureEnd } = target;
				const source = lines(file);
				const hover = evidence?.hover;
				// Short structural signatures already fit in editable rows. Don't repeat them as prose.
				let width = 0;
				for (let i = start - 1; i < signatureEnd && width <= 320; i++) width += source[i].length + 1;
				const long = signatureEnd - start >= 8 || width > 320;
				if (hover || long) {
					let preview = hover ?? "";
					if (!hover) {
						for (let i = start - 1; i < signatureEnd && preview.length < 320; i++) {
							preview += `${source[i].slice(0, 320).trim()} `;
						}
						preview = `${preview.slice(0, 320).trimEnd()}…`;
					}
					signature = `signature (${hover ? "LSP hover" : "structural"}): ${preview}`;
					if (countTokens(signature) > budget / 3) signature = undefined;
				}
				if (long) {
					implementation = target;
				} else {
					excerpts.push({
						file,
						start,
						end: signatureEnd,
						label: signature ? undefined : `signature (structural) ${target.name}`,
					});
					if (signatureEnd < end) {
						implementation = { file, start: signatureEnd + 1, end, label: `${target.name} body` };
					}
				}
			} else if (params.inspect) {
				gaps.unshift("file target: specify a declaration line for a signature");
				implementation = target;
			} else {
				excerpts.push(target);
			}
			excerpts.push(...ranges);
			let hasType = false;
			for (const { file, line } of evidence?.types ?? []) {
				if (file === target.file && line >= target.start && line <= target.end) continue;
				hasType = true;
				try {
					const decl = resolveTarget(graph, file.path, undefined, line);
					const { start, signatureEnd, end } = decl;
					const stop = decl.kind === "class" ? signatureEnd : end;
					excerpts.push({ file, start, end: stop, label: `type ${decl.name} (LSP)` });
					if (stop < end) bodies.push({ file, start: stop + 1, end, label: `${decl.name} body` });
				} catch (error) {
					if (!(error instanceof ToolError)) throw error;
					excerpts.push({ file, start: line, end: line, label: "type location (LSP)" });
					gaps.push(`could not isolate type declaration at ${file.path}:${line}`);
				}
			}
			const deps = collectDependencies(graph, target, params, gaps, signal);
			const visible = !params.fresh && deps.length ? visibleLines(this.session) : undefined;
			for (const dep of deps) {
				const { file, start, end, signatureEnd } = dep;
				let known = !!visible;
				if (visible) {
					const source = lines(file);
					for (let line = start; line <= end; line++) {
						if (!visible(file.path, line, source[line - 1])) {
							known = false;
							break;
						}
					}
				}
				const typed = params.inspect && isType(dep, true);
				if (typed) hasType = true;
				const context = params.inspect && !typed ? secondary : excerpts;
				const label = `${dep.kind} ${dep.name}${typed ? " (structural)" : ""}`;
				if (known) {
					context.push({ file, start, end: signatureEnd, label: `${label} (visible; read ${selector(dep)})` });
				} else if (dep.kind === "type" || dep.kind === "constant" || signatureEnd >= end) {
					context.push({ file, start, end, label });
				} else {
					context.push({ file, start, end: signatureEnd, label });
					bodies.push({ file, start: signatureEnd + 1, end, label: `${dep.name} body` });
				}
			}
			if (types && !hasType) {
				gaps.push("no related type declarations resolved");
			}
			if (evidence) {
				if (selected && callers !== false) {
					for (const ref of evidence.locations) selected.delete(ref.path);
					for (const file of selected) gaps.unshift(`no caller evidence in ${file}`);
				} else if (params.inspect && callers !== false && !evidence.locations.length) {
					gaps.push("no caller evidence found");
				}
				gaps.push(...evidence.gaps);
				for (const location of evidence.locations) {
					const file = graph.files.get(location.path);
					const { line, source } = location;
					if (!file || line < 1) {
						gaps.push(`missing reference source ${location.path}:${line}`);
						continue;
					}
					const label = `caller? (${source})`;
					const overlap =
						params.inspect && excerpts.find(r => r.file === file && line >= r.start && line <= r.end);
					if (overlap) (overlap.callers ??= new Map()).set(line, label);
					else excerpts.push({ file, start: line, end: line, label });
				}
			}
			if (implementation) excerpts.push(implementation);
			excerpts.push(...secondary, ...bodies);
			signal?.throwIfAborted();
			const text = renderSlice(this.session, excerpts, lines, gaps, budget, signal, signature);
			return toolResult().text(text).done();
		});
	}
}
