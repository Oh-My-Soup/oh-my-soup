import { posix } from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import surveyDescription from "../../prompts/tools/survey.md" with { type: "text" };
import type { ToolSession } from "..";
import { approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { affected, type SourceFile, type SourceGraph, sourceGraph } from "./graph";
import { fit } from "./impact";
import { importSites } from "./references";
import { bindings, program } from "./symbols";

const surveySchema = type({
	"path?": type("string").describe("Workspace-relative source file or directory (default: workspace root)"),
	"budget?": type("number.integer >= 1").describe("Output tokens including notices (default 1200, capped at 8192)"),
});

const ENTRY = /(?:^|\/)(?:index|main|cli|app|server|lib|mod|__init__|__main__)\.[^.]+$/;
const STATE = /(?:state|cache|store|registry|queue|sessions?|pool|context|manager|controller|repository|config)$/i;
const LIFECYCLE =
	/^(?:__init__|__enter__|__exit__|constructor|new|main|boot|init(?:ialize)?|setup|start|run|open|connect|register|mount|listen|subscribe|stop|shutdown|close|disconnect|unregister|unmount|unsubscribe|teardown|dispose|destroy|drop)(?:$|[A-Z_])/;
const MAX_ROWS_PER_ROLE = 16;

function workspacePath(input: string): string {
	const relative = input.replaceAll("\\", "/");
	if (relative.startsWith("/") || /[:\0\r\n]/.test(relative) || relative.split("/").includes("..")) {
		throw new ToolError("Expected a workspace-relative source file or directory.");
	}
	return posix.normalize(relative).replace(/\/$/, "");
}

/** Share the budget across roles instead of letting one barrel consume the whole report. */
function* interleave(groups: readonly string[][]): Generator<string> {
	for (let i = 0; i < MAX_ROWS_PER_ROLE; i++) {
		for (const group of groups) if (i < group.length) yield group[i];
	}
}

interface Module {
	file: SourceFile;
	entry: boolean;
	consumers: number;
	degree: number;
}

function survey(graph: SourceGraph, scope: string, budget: number, signal?: AbortSignal): string {
	const prefix = `${scope}/`;
	const inside = (path: string) => scope === "." || path === scope || path.startsWith(prefix);
	const modules: Module[] = [];
	let tests = 0;
	let internal = 0;
	let outgoing = 0;
	let incoming = 0;
	for (const file of graph.files.values()) {
		if (!inside(file.path) || /\.(?:toml|json)$/.test(file.path)) continue;
		for (const target of file.imports) {
			if (inside(target)) internal++;
			else outgoing++;
		}
		const consumers = graph.consumers.get(file.path) ?? [];
		let boundary = false;
		for (const path of consumers) {
			if (inside(path)) continue;
			incoming++;
			if (!graph.files.get(path)?.test) boundary = true;
		}
		if (file.test) tests++;
		const entry = !file.test && (boundary || ENTRY.test(file.path) || file.text.startsWith("#!"));
		modules.push({ file, entry, consumers: consumers.length, degree: consumers.length + file.imports.length });
	}
	if (!modules.length) {
		const gaps = graph.gaps.length ? ` ${graph.gaps.join("; ")}` : "";
		throw new ToolError(`No indexed JS/TS, Python or Rust source in ${scope}.${gaps}`);
	}

	// Stable ties retain the graph's lexical order. Sample both entry points and high-degree internals.
	modules.sort((a, b) => Number(a.file.test) - Number(b.file.test) || b.degree - a.degree);
	const ranked = new Set<SourceFile>();
	for (const { file, entry } of modules) {
		if (entry) ranked.add(file);
		if (ranked.size === 3) break;
	}
	for (const { file } of modules) {
		if (file.test) break;
		ranked.add(file);
		if (ranked.size >= 24) break;
	}

	const roles = new Map<string, string[]>();
	let clipped = false;
	function add(role: string, evidence: string): void {
		const rows = roles.get(role);
		if (!rows) roles.set(role, [`${role}: ${evidence}`]);
		else if (rows.length < MAX_ROWS_PER_ROLE) rows.push(`${role}: ${evidence}`);
		else clipped = true;
	}

	// Import sites also use the symbol index. Bound those parses, including out-of-scope consumers.
	const indexed = new Set<SourceFile>();
	let remaining = 768 * 1024;
	function admit(file: SourceFile): boolean {
		if (indexed.has(file)) return true;
		const limit = /\.(?:rs|pyi?)$/.test(file.path) ? 32 * 1024 : 128 * 1024;
		if (indexed.size >= 32 || file.text.length > Math.min(limit, remaining)) return false;
		remaining -= file.text.length;
		indexed.add(file);
		return true;
	}
	const anchors = new Map<SourceFile, number>();
	const external = new Set<string>();
	let analyzed = 0;
	for (const file of ranked) {
		throwIfAborted(signal);
		if (!admit(file)) continue;
		const script = !/\.(?:rs|pyi?)$/.test(file.path);
		const tree = script ? program(file) : undefined;
		if (script && !tree) continue;
		analyzed++;
		const { declarations, exports, imports } = bindings(file);
		const rust = file.path.endsWith(".rs");
		let lines: string[] | undefined;
		function moduleSite(source: string, line: number): void {
			if (file.modules?.has(source) || external.has(source)) return;
			if (source.length > 128 || !/^(?:node:|bun:)?@?[\w-]+(?:(?:[./]|::)[\w-]+)*$/.test(source)) return;
			if (external.size < MAX_ROWS_PER_ROLE) external.add(source);
			add("External?", `${file.path}:${line} → ${source}`);
		}
		if (tree) {
			for (const node of tree.body) {
				if (node.type === "ExportAllDeclaration") {
					if (!anchors.has(file)) anchors.set(file, node.loc!.start.line);
					add("Public", `${file.path}:${node.loc!.start.line} export *`);
				}
				if (
					(node.type === "ImportDeclaration" ||
						node.type === "ExportNamedDeclaration" ||
						node.type === "ExportAllDeclaration") &&
					node.source
				) {
					moduleSite(node.source.value, node.loc!.start.line);
				}
			}
		} else {
			for (const { source, line } of imports.values()) if (source) moduleSite(source, line);
		}
		for (const [name, binding] of exports) {
			if (rust && !/^\s*pub\s/.test((lines ??= file.text.split("\n"))[binding.line - 1])) continue;
			if (!script && !rust && (name.startsWith("_") || (binding.source && !file.path.endsWith("__init__.py"))))
				continue;
			if (name.length > 128 || /[\r\n]/.test(name)) continue;
			if (!anchors.has(file)) anchors.set(file, binding.line);
			add("Public", `${file.path}:${binding.line} ${name}`);
		}
		for (const { name, kind, start } of declarations) {
			if (name.length > 128 || /[\r\n]/.test(name)) continue;
			const leaf = name.slice(name.lastIndexOf(".") + 1);
			if (kind === "function") {
				if (LIFECYCLE.test(leaf)) add("Lifecycle", `${file.path}:${start} ${name}`);
				if (name === "main") anchors.set(file, start);
			} else if (
				((kind !== "type" || rust) && STATE.test(leaf)) ||
				(kind === "constant" &&
					(name.includes(".") ||
						/\b(?:let|var|static|new (?:Weak)?(?:Map|Set))\b/.test((lines ??= file.text.split("\n"))[start - 1])))
			) {
				add("State owner", `${file.path}:${start} ${name}`);
			}
		}
	}

	function edge(role: string, file: SourceFile, target: string): void {
		if (roles.get(role)?.length === MAX_ROWS_PER_ROLE) {
			clipped = true;
			return;
		}
		let site: number | undefined;
		if (admit(file)) {
			importSites(file, target, line => {
				site ??= line;
			});
		}
		add(role, `${file.path}${site ? `:${site}` : ""} → ${target}`);
	}
	const selector = (file: SourceFile) => `${file.path}:${anchors.get(file) ?? 1}`;
	for (const { file, entry, consumers, degree } of modules) {
		throwIfAborted(signal);
		if (entry) add("Entry", selector(file));
		if (!file.test && degree >= 2) add("Hub", `${selector(file)} (${consumers} in, ${file.imports.length} out)`);
		if (file.test && !file.imports.length) add("Test", selector(file));
		for (const target of file.imports) {
			edge(file.test ? "Test" : inside(target) ? "Internal" : "Outgoing", file, target);
		}
		for (const path of graph.consumers.get(file.path) ?? []) {
			if (inside(path)) continue;
			const consumer = graph.files.get(path)!;
			if (!consumer.test) edge("Consumer", consumer, file.path);
		}
	}
	if (scope !== ".") {
		const distance = affected(
			graph,
			modules.map(module => module.file.path),
			3,
		);
		for (const [path, hop] of distance) {
			if (!hop || inside(path)) continue;
			const file = graph.files.get(path)!;
			if (!file.test) continue;
			const via = file.imports.find(target => distance.get(target) === hop - 1)!;
			edge(hop === 1 ? "Test" : `Test (${hop} hops)`, file, via);
		}
	}

	function* rows(): Generator<string> {
		yield `${scope}: ${modules.length} files (${tests} tests); static imports: ${internal} internal, ${outgoing} outgoing, ${incoming} incoming. Roles heuristic.`;
		const first = ranked.values().next().value ?? modules[0].file;
		yield `Read 1: ${selector(first)}`;
		if (analyzed < modules.length - tests) {
			yield `Partial: symbols in ${analyzed}/${modules.length - tests} non-test files`;
		}
		for (const gap of graph.gaps) yield `Partial: ${gap}`;
		if (clipped) yield "Partial: top examples per role";
		const order = [
			"Entry",
			"Public",
			"State owner",
			"Lifecycle",
			"Internal",
			"Outgoing",
			"External?",
			"Consumer",
			"Test",
			"Test (2 hops)",
			"Test (3 hops)",
			"Hub",
		];
		const groups = order.map(role => roles.get(role) ?? []);
		let read = 1;
		for (const { file } of modules) {
			if (read === 4) break;
			if (file !== first) yield `Read ${++read}: ${selector(file)}`;
		}
		yield* interleave(groups);
	}
	return fit(rows(), budget);
}

export class SurveyTool implements AgentTool<typeof surveySchema> {
	readonly name = "survey";
	readonly label = "Survey";
	readonly approval = "read" as const;
	readonly loadMode = "discoverable";
	readonly strict = true;
	readonly approvalCacheTargets = (): readonly string[] => [
		approvalTreeSearchKey(approvalDirectoryKey(this.session.cwd)),
	];
	readonly summary = "Map subsystem entry points, interfaces, state owners, dependencies, tests and reading order";
	readonly description = surveyDescription.trim();
	readonly parameters = surveySchema;

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof surveySchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		const scope = workspacePath(params.path ?? ".");
		const budget = params.budget ?? 1200;
		if (!Number.isSafeInteger(budget) || budget < 1) throw new ToolError("budget must be a positive integer");
		const graph = await sourceGraph(this.session, signal);
		throwIfAborted(signal);
		return toolResult()
			.text(survey(graph, scope, Math.min(budget, 8192), signal))
			.done();
	}
}
