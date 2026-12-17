import * as path from "node:path";
import type { Node } from "@babel/types";
import { astMatch, nodeChainAt, search } from "@oh-my-soup/pi-natives";
import { countNewlines, untilAborted } from "@oh-my-soup/pi-utils";
import {
	getActiveOrPendingClient,
	getOrCreateClient,
	reconcileFileFromDisk,
	reconcileOpenFilesFromDisk,
	sendRequest,
	waitForProjectLoaded,
} from "../../lsp/client";
import { getConfig } from "../../lsp/config";
import { normalizeLocationResult } from "../../lsp/diagnostics";
import { getLspServersForFile, isProjectAwareLspServer } from "../../lsp/servers";
import { cfgLspEnabled } from "../../lsp/settings";
import type { Hover, Location, LocationLink, LspClient, Position } from "../../lsp/types";
import { fileToUri, uriToFile } from "../../lsp/uri";
import { extractHoverText } from "../../lsp/utils";
import { getLanguageFromPath } from "../../utils/lang-from-path";
import type { ToolSession } from "..";
import { relativeSearchResultPath } from "../path-utils";
import { throwIfAborted } from "../tool-errors";
import type { SourceFile, SourceGraph } from "./graph";
import { bindings, type Declaration, declarationPosition, importFile, program, scriptUses } from "./symbols";

const LSP_TIMEOUT_MS = 3500;
const INFERENCE_TIMEOUT_MS = 2500;
const MAX_LOCATIONS = 128;
const MAX_EDGES = 256;

interface EvidenceOptions {
	inspect?: boolean;
	types?: boolean;
	callers?: ReadonlySet<string> | false;
}

interface Reference {
	path: string;
	line: number;
	source: "lsp" | "inferred";
}

interface Evidence {
	locations: Reference[];
	gaps: string[];
	hover?: string;
	types?: { file: SourceFile; line: number }[];
}

function lspAuthorized(session: ToolSession): boolean {
	if (session.enableLsp === false || !cfgLspEnabled.get(session.settings)) return false;
	if (session.toolAllowlist && !session.toolAllowlist.includes("lsp")) return false;
	if (!(session.getEnabledToolNames?.().includes("lsp") ?? session.isToolActive?.("lsp"))) return false;
	return !session.getToolSources || session.getToolSources().lsp?.startsWith("builtin\0") === true;
}

async function prepareClient(
	session: ToolSession,
	file: SourceFile,
	signal: AbortSignal,
): Promise<LspClient | undefined> {
	const absolute = path.resolve(session.cwd, file.path);
	const server = getLspServersForFile(getConfig(session.cwd), absolute).find(([, config]) =>
		isProjectAwareLspServer(config),
	);
	if (!server) return;
	// A read-only graph query must not launch a project-provided executable in a restricted session.
	const client =
		session.restrictToolNames || session.toolAllowlist || session.lspReadOnly
			? await getActiveOrPendingClient(server[1], session.cwd, signal)
			: await getOrCreateClient(server[1], session.cwd, LSP_TIMEOUT_MS, signal);
	throwIfAborted(signal);
	if (!client || client.status !== "ready") return;
	await reconcileFileFromDisk(client, absolute, signal);
	if (client.activeProgressTokens.size) await waitForProjectLoaded(client, signal);
	await reconcileOpenFilesFromDisk(client, signal, undefined, "close");
	if (client.openFiles.has(fileToUri(absolute))) return client;
}

/** One synchronized document and deadline; failure of one provider must not discard the others. */
async function requestEvidence(
	client: LspClient,
	uri: string,
	position: Position,
	options: EvidenceOptions,
	gaps: Set<string>,
	signal: AbortSignal,
) {
	async function request(action: "references" | "hover" | "typeDefinition") {
		const method = `textDocument/${action}`;
		if (!client.serverCapabilities?.[`${action}Provider`]) {
			const registrations = client.dynamicCapabilityRegistrations;
			if (!registrations || !Array.from(registrations.values()).includes(method)) return;
		}
		const query = { textDocument: { uri }, position };
		const params = action === "references" ? { ...query, context: { includeDeclaration: false } } : query;
		try {
			return await sendRequest(client, method, params, signal);
		} catch {
			gaps.add(`LSP ${action} ${signal.aborted ? "timeout" : "request failed"}`);
		}
	}
	const [refs, hover, types] = await Promise.all([
		options.callers !== false ? request("references") : undefined,
		options.inspect ? request("hover") : undefined,
		options.types ? request("typeDefinition") : undefined,
	]);
	return {
		locations: Array.isArray(refs) ? (refs as Location[]) : [],
		hover: (hover as Hover | null)?.contents,
		types: types as Location | Location[] | LocationLink | LocationLink[] | null,
	};
}

function compactHover(contents: Hover["contents"]): string | undefined {
	const text = extractHoverText(contents).trim();
	// Prefer the signature fence over documentation. A hover is never a source row.
	const signature = /```[^\n]*\n([\s\S]*?)```/.exec(text)?.[1] ?? text.split(/\n\s*\n/, 1)[0];
	const compact = signature.trim().replace(/\s+/g, " ");
	return compact.length > 320 ? `${compact.slice(0, 319)}…` : compact || undefined;
}

/** Follow a binding, not every equal spelling in files that happen to import its module. */
async function localNames(
	graph: SourceGraph,
	root: SourceFile,
	owner: string,
	gaps: Set<string>,
	deadline: number,
	signal?: AbortSignal,
): Promise<Map<SourceFile, Set<string>>> {
	const names = new Map<SourceFile, Set<string>>();
	const queue: [SourceFile, string][] = [];
	const seen = new Set<string>();
	function publish(file: SourceFile, name: string): void {
		const key = `${file.path}\0${name}`;
		if (seen.has(key)) return;
		if (queue.length >= MAX_EDGES) {
			gaps.add("re-export traversal limited");
			return;
		}
		seen.add(key);
		queue.push([file, name]);
	}
	function use(file: SourceFile, local: string): void {
		let locals = names.get(file);
		if (!locals) names.set(file, (locals = new Set()));
		if (locals.has(local)) return;
		locals.add(local);
		for (const [alias, binding] of bindings(file).exports) {
			if (binding.source) continue;
			if (binding.name === local) publish(file, alias);
			else if (local.startsWith(`${binding.name}.`)) publish(file, alias + local.slice(binding.name.length));
		}
	}
	use(root, owner);
	let edges = 0;
	for (const [source, exported] of queue) {
		const [symbol, property] = exported.split(".");
		for (const consumer of graph.consumers.get(source.path) ?? []) {
			if (++edges > MAX_EDGES || performance.now() >= deadline) {
				gaps.add("reverse import traversal limited");
				return names;
			}
			if (edges % 16 === 0) await Bun.sleep(0);
			throwIfAborted(signal);
			const file = graph.files.get(consumer);
			if (!file) continue;
			const fromSource = (raw: string) => importFile(graph, file, raw) === source;
			const { imports, exports, stars } = bindings(file);
			for (const [local, binding] of imports) {
				if (!binding.source || !fromSource(binding.source)) continue;
				if (binding.name === symbol) use(file, property ? `${local}.${property}` : local);
				else if (binding.name === "*" && !property) use(file, `${local}.${symbol}`);
			}
			for (const [alias, binding] of exports) {
				if (!binding.source || !fromSource(binding.source)) continue;
				if (binding.name === symbol) publish(file, property ? `${alias}.${property}` : alias);
				else if (binding.name === "*" && !property) publish(file, `${alias}.${symbol}`);
			}
			if (symbol !== "default" && !exports.has(symbol) && stars.some(fromSource)) {
				if (/\.(rs|pyi?|py3)$/.test(file.path)) use(file, exported);
				publish(file, exported);
			}
		}
	}
	return names;
}

/** File targets have no identifier. Show the actual incoming import sites instead. */
export function importSites(file: SourceFile, target: string, add: (line: number) => void): void {
	const modules = file.modules;
	if (!modules) return;
	const tree = program(file);
	if (tree) {
		for (const node of tree.body) {
			if (
				(node.type === "ImportDeclaration" ||
					node.type === "ExportNamedDeclaration" ||
					node.type === "ExportAllDeclaration") &&
				node.source &&
				modules.get(node.source.value) === target
			)
				add(node.loc!.start.line);
		}
		return;
	}
	for (const binding of bindings(file).imports.values()) {
		if (binding.source && modules.get(binding.source) === target) add(binding.line);
	}
	for (const [specifier, resolved] of modules) {
		if (resolved !== target) continue;
		const pattern = `^\\s*(?:pub\\s+)?(?:mod\\s+|(?:use|from)\\s+.*)${RegExp.escape(specifier)}(?:;|\\s+import\\s+\\*|::\\*)`;
		for (const match of search(file.text, { pattern, maxCount: MAX_LOCATIONS }).matches) add(match.lineNumber);
	}
}

/** Infer instance dispatch only with evidence for the receiver in this lexical scope. */
function methodUses(tree: Node, names: Set<string>, member: string, add: (line: number) => void): void {
	function owner(node: Node): boolean {
		if (node.type === "Identifier") return names.has(node.name);
		if (node.type === "TSQualifiedName" && node.left.type === "Identifier") {
			return names.has(`${node.left.name}.${node.right.name}`);
		}
		return (
			node.type === "MemberExpression" &&
			!node.computed &&
			node.object.type === "Identifier" &&
			node.property.type === "Identifier" &&
			names.has(`${node.object.name}.${node.property.name}`)
		);
	}
	function visit(node: Node, inherited: Set<string>, inClass: boolean): void {
		let receivers = inherited;
		function bind(id: Node, init?: Node | null): void {
			if (id.type !== "Identifier") return;
			const type = id.typeAnnotation?.type === "TSTypeAnnotation" ? id.typeAnnotation.typeAnnotation : undefined;
			const instance =
				(init?.type === "NewExpression" && owner(init.callee)) ||
				(type?.type === "TSTypeReference" && owner(type.typeName));
			if (!instance && !receivers.has(id.name)) return;
			if (receivers === inherited) receivers = new Set(inherited);
			if (instance) receivers.add(id.name);
			else receivers.delete(id.name);
		}
		if (node.type === "ClassDeclaration" || node.type === "ClassExpression") {
			inClass = !!node.id && names.has(node.id.name);
		} else if (node.type === "BlockStatement" || node.type === "Program") {
			for (const statement of node.body) {
				const item = statement.type === "ExportNamedDeclaration" ? statement.declaration : statement;
				if (item?.type === "VariableDeclaration") {
					for (const decl of item.declarations) bind(decl.id, decl.init);
				}
			}
		} else if ("params" in node) {
			for (const param of node.params) bind(param);
		} else if (node.type === "MemberExpression" || node.type === "OptionalMemberExpression") {
			const { object, property } = node;
			const key =
				property.type === "PrivateName"
					? `#${property.id.name}`
					: property.type === "StringLiteral"
						? property.value
						: property.type === "Identifier" && !node.computed
							? property.name
							: undefined;
			if (
				key === member &&
				((object.type === "ThisExpression" && inClass) ||
					(object.type === "NewExpression" && owner(object.callee)) ||
					(object.type === "Identifier" ? receivers.has(object.name) : owner(object)))
			)
				add(property.loc!.start.line);
		}
		for (const key in node) {
			if (key === "loc" || key === "extra") continue;
			const child: unknown = node[key as keyof Node];
			if (Array.isArray(child)) {
				for (const item of child) if (item?.type) visit(item, receivers, inClass);
			} else if (child && typeof child === "object" && "type" in child) {
				visit(child as Node, receivers, inClass);
			}
		}
	}
	visit(tree, names, false);
}

async function inferUses(
	file: SourceFile,
	names: Set<string>,
	member: string | undefined,
	localDeclaration: Declaration | undefined,
	add: (line: number) => void,
	gaps: Set<string>,
	signal?: AbortSignal,
): Promise<void> {
	const tree = program(file);
	if (tree) {
		if (member) return methodUses(tree, names, member, add);
		scriptUses(tree, (name, node, property) => {
			if (names.has(name) || (property && names.has(`${name}.${property}`))) {
				add(node.loc!.start.line);
			}
		});
		return;
	}
	const lang = getLanguageFromPath(file.path);
	if (!lang) {
		gaps.add("unsupported reference language");
		return;
	}
	const patterns = Array.from(names, name => (member ? `${name}${lang === "rust" ? "::" : "."}${member}` : name));
	const enclosing =
		member && localDeclaration
			? nodeChainAt({ code: file.text, path: file.path, line: localDeclaration.start })?.find(node =>
					/^(class_definition|impl_item|trait_item)$/.test(node.kind),
				)
			: undefined;
	if (enclosing) patterns.push(`self.${member}`);
	if (member && lang === "python") {
		for (const name of names) patterns.push(`${name}($$$).${member}`);
	}
	try {
		const result = await astMatch({
			source: file.text,
			lang,
			patterns,
			signal,
			timeoutMs: 500,
			limit: MAX_LOCATIONS,
		});
		if (result.limitReached || result.parseErrors?.length) gaps.add("partial syntax matches");
		const imports = new Set(Array.from(bindings(file).imports.values(), binding => binding.line));
		for (const match of result.matches) {
			if (
				enclosing &&
				match.text.startsWith("self.") &&
				(match.startLine < enclosing.startLine || match.startLine > enclosing.endLine)
			)
				continue;
			if (!imports.has(match.startLine)) add(match.startLine);
		}
	} catch {
		throwIfAborted(signal);
		gaps.add("syntax matching unavailable");
	}
}

export async function references(
	session: ToolSession,
	graph: SourceGraph,
	decl: Declaration,
	signal?: AbortSignal,
	options: EvidenceOptions = {},
): Promise<Evidence> {
	throwIfAborted(signal);
	const locations: Reference[] = [];
	const evidence: Omit<Evidence, "gaps"> = { locations };
	const { callers } = options;
	const gaps = new Set<string>();
	const seen = new Set<string>();
	const position = declarationPosition(decl);
	function add(file: SourceFile, line: number, source: Reference["source"]): void {
		if (decl.name && file.path === decl.file.path && line === (position?.line ?? decl.start)) return;
		const key = `${file.path}\0${line}`;
		if (seen.has(key)) return;
		if (locations.length >= MAX_LOCATIONS) {
			gaps.add("reference lines limited");
			return;
		}
		seen.add(key);
		locations.push({ path: file.path, line, source });
	}
	if (position && lspAuthorized(session)) {
		const deadline = AbortSignal.timeout(LSP_TIMEOUT_MS);
		const bounded = signal ? AbortSignal.any([signal, deadline]) : deadline;
		const at = { line: position.line - 1, character: position.column - 1 };
		try {
			const client = await untilAborted(bounded, () => prepareClient(session, decl.file, bounded));
			const result = client
				? await requestEvidence(
						client,
						fileToUri(path.resolve(session.cwd, decl.file.path)),
						at,
						options,
						gaps,
						bounded,
					)
				: undefined;
			throwIfAborted(signal);
			const lengths = new Map<SourceFile, number>();
			function locate(location: Location, kind: "reference" | "type") {
				const file = location?.uri?.startsWith("file://")
					? graph.files.get(relativeSearchResultPath(session.cwd, uriToFile(location.uri)))
					: undefined;
				if (!file) {
					gaps.add(`LSP ${kind} outside source graph omitted`);
					return;
				}
				if (kind === "reference" && callers && !callers.has(file.path)) return;
				let length = lengths.get(file);
				if (length === undefined) {
					length = countNewlines(file.text) + (file.text.endsWith("\n") ? 0 : 1);
					lengths.set(file, length);
				}
				const line = location.range?.start?.line + 1;
				if (Number.isSafeInteger(line) && line >= 1 && line <= length) return { file, line };
				gaps.add("invalid LSP locations omitted");
			}
			if (result?.hover) evidence.hover = compactHover(result.hover);
			let inspected = 0;
			for (const location of result?.locations ?? []) {
				if (++inspected > MAX_LOCATIONS * 8 || locations.length === MAX_LOCATIONS) {
					gaps.add("LSP reference list limited");
					break;
				}
				const ref = locate(location, "reference");
				if (ref) add(ref.file, ref.line, "lsp");
			}
			if (result?.types) {
				const types = normalizeLocationResult(result.types);
				if (types.length > MAX_LOCATIONS) gaps.add("LSP type definitions limited");
				for (const location of types.slice(0, MAX_LOCATIONS)) {
					const type = locate(location, "type");
					if (type) (evidence.types ??= []).push(type);
				}
			}
		} catch {
			throwIfAborted(signal);
			gaps.add(deadline.aborted ? "LSP evidence timeout" : "LSP evidence request failed");
		}
		if (locations.length) return { ...evidence, gaps: [...gaps] };
	}
	if (callers === false) return { ...evidence, gaps: [...gaps] };
	const deadline = performance.now() + INFERENCE_TIMEOUT_MS;
	if (!decl.name) {
		gaps.add("file target: static import sites only");
		let edges = 0;
		for (const consumer of graph.consumers.get(decl.file.path) ?? []) {
			if (callers && !callers.has(consumer)) continue;
			if (edges && edges % 16 === 0) await Bun.sleep(0);
			throwIfAborted(signal);
			if (++edges > MAX_EDGES || locations.length === MAX_LOCATIONS || performance.now() >= deadline) {
				gaps.add("import sites limited");
				break;
			}
			const file = graph.files.get(consumer);
			if (file) importSites(file, decl.file.path, line => add(file, line, "inferred"));
		}
	} else {
		gaps.add("no in-graph LSP references; inferred uses may miss aliases, dispatch and dynamic imports");
		const [owner, member] = decl.name.split(".");
		const locals = await localNames(graph, decl.file, owner, gaps, deadline, signal);
		let visited = 0;
		for (const [file, names] of locals) {
			if (callers && !callers.has(file.path)) continue;
			if (++visited % 16 === 0) await Bun.sleep(0);
			throwIfAborted(signal);
			if (locations.length === MAX_LOCATIONS || performance.now() >= deadline) {
				gaps.add("reference lines limited");
				break;
			}
			await inferUses(
				file,
				names,
				member,
				file === decl.file ? decl : undefined,
				line => add(file, line, "inferred"),
				gaps,
				signal,
			);
		}
	}
	throwIfAborted(signal);
	return { ...evidence, gaps: [...gaps] };
}
