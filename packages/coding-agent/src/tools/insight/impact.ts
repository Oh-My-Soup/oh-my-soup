import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { countTokens, search } from "@oh-my-soup/pi-natives";
import { TRUNCATE_LENGTHS } from "@oh-my-soup/pi-tui/render/render-utils";
import { singleLine, truncateToWidth } from "@oh-my-soup/pi-tui/utils";
import impactDescription from "../../prompts/tools/impact.md" with { type: "text" };
import type { ToolSession } from "..";
import { approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { affected, type SourceFile, sourceGraph } from "./graph";
import { importSites, references } from "./references";
import { bindings, type Declaration, resolveTarget } from "./symbols";

const impactSchema = type({
	target: type("string").describe("Symbol, qualified name or workspace-relative file path"),
	"file?": type("string").describe("Declaring file for an ambiguous symbol"),
	"line?": type("number.integer >= 1").describe("1-based declaration line"),
	"depth?": type("number.integer >= 0").describe("Reverse import hops (default 3; 0 = declaring file only)"),
	"budget?": type("number.integer >= 1").describe("Output tokens (default 1200, capped at 8192)"),
});

const contracts = [
	[
		"RPC",
		/\b(?:jsonrpc|rpc|grpc|trpc|ipc|ipcMain|ipcRenderer|sendRequest|sendNotification|onRequest|onNotification)\b/i,
	],
	[
		"persistence",
		/\b(?:persistence|persist|storage|database|sqlite|sql|migrations?|indexedDB|localStorage|writeFile)\b/i,
	],
	["native", /\b(?:native|natives|napi|ffi|dlopen|wasm)\b|\.node\b/i],
	["wire format", /\b(?:protobuf|serde|serialize|deserialize|schema|codec)\b/i],
] as const;
const reexport = /^\s*(?:export\s+(?:type\s+)?(?:\*|\{[^}]*(?:\}\s*from\b|$))|pub\s+use\b)/;
const exported = /^\s*(?:export\b|pub\s|module\.exports\b|exports\.)/;
const candidates = [...contracts.map(([, pattern]) => pattern.source), exported.source].join("|");

type LineRefs = Map<number, "lsp" | "inferred">;

/** One file header and one excerpt per line, even when a re-export is also a reference. */
function* fileEvidence(
	file: SourceFile,
	decl: Declaration,
	distance: ReadonlyMap<string, number>,
	refs?: LineRefs,
): Generator<string> {
	const hop = distance.get(file.path)!;
	const role = hop === 0 ? "target" : hop === 1 ? "direct" : `transitive ${hop}`;
	const evidence = new Map<number, string[]>();
	function mark(line: number, label: string): void {
		const labels = evidence.get(line);
		if (labels) labels.push(label);
		else evidence.set(line, [label]);
	}
	if (hop === 0) evidence.set(decl.start, []);
	const via = hop > 0 && file.imports.find(path => distance.get(path) === hop - 1);
	if (via && (hop > 1 || decl.name || !refs)) {
		importSites(file, via, line => evidence.set(line, []));
	}
	const boundaries = new Set<string>();
	// The export may be separate from the declaration, or export the method's owner.
	if (hop === 0 && decl.name && !file.test) {
		const owner = decl.name.split(".", 1)[0];
		for (const binding of bindings(file).exports.values()) {
			if (binding.source || binding.name !== owner) continue;
			mark(binding.line, "public API");
			boundaries.add("public API");
			break;
		}
	}
	const pathHints: string[] = [];
	if (!file.test) {
		for (const [name, pattern] of contracts) {
			if (pattern.test(file.path)) {
				pathHints.push(name);
				boundaries.add(name);
			}
		}
	}
	const hits = file.test ? undefined : search(file.text, { pattern: candidates, ignoreCase: true });
	if (hits?.error) throw new ToolError(hits.error);
	for (const { line, lineNumber } of hits?.matches ?? []) {
		if (/^\s*(?:\/\/|\/\*|\*|# )/.test(line)) continue;
		if (!boundaries.has("barrel") && (hop === 0 || evidence.has(lineNumber)) && reexport.test(line)) {
			mark(lineNumber, "public API/barrel");
			boundaries.add("barrel");
		} else if (
			hop === 0 &&
			(!decl.name || lineNumber === decl.start) &&
			!boundaries.has("public API") &&
			exported.test(line)
		) {
			mark(lineNumber, "public API");
			boundaries.add("public API");
		}
		for (const [name, pattern] of contracts) {
			if (boundaries.has(name) || !pattern.test(line)) continue;
			mark(lineNumber, name);
			boundaries.add(name);
		}
	}
	if (refs) {
		for (const [line, source] of refs) mark(line, `ref ${source}`);
	}
	let header = `${role}${file.test ? " test" : ""} ${file.path}`;
	let suffix = via && hop > 1 ? ` ← ${via}` : "";
	if (pathHints.length) suffix += ` [${pathHints.join(", ")}]`;
	if (!evidence.size) {
		yield header + suffix;
		return;
	}
	const lines = file.text.split("\n");
	const ordered = [...evidence.keys()].sort((a, b) => {
		if (hop === 0 && a !== b) {
			if (a === decl.start) return -1;
			if (b === decl.start) return 1;
		}
		return a - b;
	});
	for (const line of ordered) {
		const tags = evidence.get(line)!;
		const snippet = truncateToWidth(singleLine(lines[line - 1]?.trim() ?? ""), TRUNCATE_LENGTHS.LINE);
		yield `${header}:${line}${suffix}${tags.length ? ` [${tags.join(", ")}]` : ""} ${snippet}`.trimEnd();
		suffix = "";
		header = "  ";
	}
}

/** Stop materializing evidence at the first omitted row. Count the final joined text too. */
export function fit(rows: Iterable<string>, budget: number): string {
	const kept: string[] = [];
	let tokens = 0;
	let partial = false;
	for (const row of rows) {
		tokens += countTokens(`${row}\n`);
		if (tokens > budget) {
			partial = true;
			break;
		}
		kept.push(row);
	}
	if (!partial) {
		const text = kept.join("\n");
		if (countTokens(text) <= budget) return text;
	}
	const notice = "Partial: token budget reached";
	while (kept.length) {
		const text = `${kept.join("\n")}\n${notice}`;
		if (countTokens(text) <= budget) return text;
		kept.pop();
	}
	return countTokens(notice) <= budget ? notice : "…";
}

export class ImpactTool implements AgentTool<typeof impactSchema> {
	readonly name = "impact";
	readonly label = "Impact";
	readonly approval = "read" as const;
	readonly loadMode = "discoverable";
	readonly strict = true;
	readonly approvalCacheTargets = (): readonly string[] => [
		approvalTreeSearchKey(approvalDirectoryKey(this.session.cwd)),
	];
	readonly summary = "Trace references, consumers, affected tests and contract boundaries before changing code";
	readonly description = impactDescription.trim();
	readonly parameters = impactSchema;

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof impactSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		const { target, file, line, depth = 3, budget = 1200 } = params;
		if (!Number.isSafeInteger(depth) || depth < 0) throw new ToolError("depth must be a non-negative integer");
		if (!Number.isSafeInteger(budget) || budget < 1) throw new ToolError("budget must be a positive integer");
		const graph = await sourceGraph(this.session, signal);
		throwIfAborted(signal);
		const decl = resolveTarget(graph, target, file, line);
		const distance = affected(graph, [decl.file.path], depth);
		const refs = await references(this.session, graph, decl, signal);
		throwIfAborted(signal);
		const byFile = new Map<string, LineRefs>();
		let refCount = 0;
		let outside = 0;
		for (const { path, line, source } of refs.locations) {
			if (!distance.has(path)) {
				outside++;
				continue;
			}
			let lines = byFile.get(path);
			if (!lines) {
				lines = new Map();
				byFile.set(path, lines);
			}
			lines.set(line, source);
			refCount++;
		}
		const gaps = new Set([...graph.gaps, ...refs.gaps]);
		if (outside) gaps.add(`${outside} references outside import scope`);
		let direct = 0;
		let tests = 0;
		for (const [path, hop] of distance) {
			if (hop === 1) direct++;
			if (graph.files.get(path)?.test) tests++;
			if (hop === depth && graph.consumers.get(path)?.some(next => !distance.has(next))) {
				gaps.add("deeper consumers beyond depth");
			}
		}
		function* rows(): Generator<string> {
			const refSummary = decl.name ? `${decl.name}: ${refCount} reference lines; ` : "";
			yield `${refSummary}${direct} direct, ${distance.size - direct - 1} transitive consumers; affected tests: ${tests} (depth ${depth})`;
			yield "Consumers, tests and boundaries inferred; dynamic and external uses may be missing.";
			for (const gap of [...gaps].sort()) yield `Partial: ${singleLine(gap)}`;
			for (const path of distance.keys()) {
				throwIfAborted(signal);
				const source = graph.files.get(path);
				if (source) yield* fileEvidence(source, decl, distance, byFile.get(path));
			}
		}
		return toolResult()
			.text(fit(rows(), Math.min(budget, 8192)))
			.done();
	}
}
