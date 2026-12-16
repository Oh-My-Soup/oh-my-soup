import { posix } from "node:path";
import type * as BabelParser from "@babel/parser";
import type { Node, Program } from "@babel/types";
import { nodeChainAt } from "@oh-my-soup/pi-natives";
import { countNewlines, isRecord } from "@oh-my-soup/pi-utils";
import { ToolError } from "../tool-errors";
import { cacheableSpecifier, type SourceFile, type SourceGraph, sourceEvidence } from "./graph";
import { ImportResolver, pythonImports, rustImports } from "./imports";

export interface Declaration {
	file: SourceFile;
	name: string;
	start: number;
	end: number;
	signatureEnd: number;
	kind: "type" | "constant" | "function" | "class" | "other";
}

export interface Binding {
	name: string;
	source?: string;
	line: number;
}

interface ModuleIndex {
	tree?: Program;
	locationsOnly?: boolean;
	declarations: Declaration[];
	imports: Map<string, Binding>;
	exports: Map<string, Binding>;
	stars: string[];
}

// SourceFile is an immutable graph snapshot. Do not keep a workspace worth of ASTs
// alive just because the graph is still current.
const indexes = new WeakMap<SourceFile, WeakRef<ModuleIndex>>();
const positions = new WeakMap<Declaration, { line: number; column: number }>();
const roots = new WeakMap<Declaration, Node>();
const ordinals = new WeakMap<Declaration, number>();

export function declarationPosition(decl: Declaration): { line: number; column: number } | undefined {
	return positions.get(decl);
}

/** A cached location is sufficient for navigation. Only hydrate a script's
 * syntax tree for consumers that need nodes (including same-line siblings). */
export function declarationRoot(decl: Declaration): Node | undefined {
	const known = roots.get(decl);
	if (known) return known;
	const ordinal = ordinals.get(decl);
	if (ordinal === undefined) return;
	const actual = index(decl.file, true).declarations[ordinal];
	if (!actual || actual.name !== decl.name || actual.start !== decl.start || actual.end !== decl.end) return;
	const node = roots.get(actual);
	if (node) roots.set(decl, node);
	return node;
}

export function program(file: SourceFile): Program | undefined {
	return index(file, true).tree;
}

export function bindings(file: SourceFile): {
	declarations: readonly Declaration[];
	imports: ReadonlyMap<string, Binding>;
	exports: ReadonlyMap<string, Binding>;
	stars: readonly string[];
} {
	return index(file);
}

const SYMBOL_NAME = /^(?:\*|#?[$_\p{ID_Start}][$_\p{ID_Continue}]*(?:\.#?[$_\p{ID_Start}][$_\p{ID_Continue}]*)?)$/u;
const MAX_SYMBOLS = 2048;

function symbolName(value: unknown): value is string {
	return typeof value === "string" && value.length <= 256 && SYMBOL_NAME.test(value);
}

function packIndex(info: ModuleIndex): unknown {
	if (info.declarations.length + info.imports.size + info.exports.size + info.stars.length > MAX_SYMBOLS) return;
	if (!info.stars.every(cacheableSpecifier)) return;
	const declarations = [];
	for (const decl of info.declarations) {
		// Quoted member names and import literals can contain arbitrary source.
		if (!symbolName(decl.name)) return;
		const position = positions.get(decl);
		declarations.push([
			decl.name,
			decl.kind,
			decl.start,
			decl.end,
			decl.signatureEnd,
			position?.line,
			position?.column,
		]);
	}
	const bindings = [];
	for (const table of [info.imports, info.exports]) {
		for (const [local, { name, source, line }] of table) {
			if (!symbolName(local) || !symbolName(name) || (source !== undefined && !cacheableSpecifier(source))) return;
			bindings.push([table === info.imports, local, name, source, line]);
		}
	}
	return { declarations, bindings, stars: info.stars };
}

function unpackIndex(file: SourceFile, data: unknown, script: boolean): ModuleIndex | undefined {
	if (!isRecord(data)) return;
	const { declarations, bindings, stars } = data;
	if (
		!Array.isArray(declarations) ||
		!Array.isArray(bindings) ||
		!Array.isArray(stars) ||
		declarations.length + bindings.length + stars.length > MAX_SYMBOLS ||
		!stars.every(cacheableSpecifier)
	)
		return;
	const result: ModuleIndex = {
		locationsOnly: script,
		declarations: [],
		imports: new Map(),
		exports: new Map(),
		stars,
	};
	function valid(n: unknown): n is number {
		return typeof n === "number" && Number.isInteger(n) && n >= 1 && n <= file.text.length + 1;
	}
	for (const row of declarations) {
		if (!Array.isArray(row) || row.length !== 7) return;
		const [name, kind, start, end, signatureEnd, line, column] = row;
		if (
			!symbolName(name) ||
			(kind !== "type" && kind !== "constant" && kind !== "function" && kind !== "class" && kind !== "other") ||
			!valid(start) ||
			!valid(end) ||
			!valid(signatureEnd) ||
			signatureEnd < start ||
			signatureEnd > end
		)
			return;
		const decl: Declaration = { file, name, kind, start, end, signatureEnd };
		if (line !== null || column !== null) {
			if (!valid(line) || !valid(column) || line < start || line > end) return;
			positions.set(decl, { line, column });
		}
		if (script) ordinals.set(decl, result.declarations.length);
		result.declarations.push(decl);
	}
	for (const row of bindings) {
		if (!Array.isArray(row) || row.length !== 5) return;
		const [imported, local, name, source, line] = row;
		if (
			typeof imported !== "boolean" ||
			!symbolName(local) ||
			!symbolName(name) ||
			(source !== null && !cacheableSpecifier(source)) ||
			!valid(line)
		)
			return;
		const table = imported ? result.imports : result.exports;
		table.set(local, { name, source: source ?? undefined, line });
	}
	return result;
}

function index(file: SourceFile, needTree = false): ModuleIndex {
	const cached = indexes.get(file)?.deref();
	if (cached && !(needTree && cached.locationsOnly)) return cached;
	const script = /\.[cm]?[jt]sx?$/i.test(file.path);
	const shared = !cached && sourceEvidence(file);
	// A native binding can change from a symbol to a namespace without a
	// change to this file. Bind those indexes to the resolved edges.
	const key =
		shared &&
		shared.cache.key(`symbols/${shared.key}`, !script && file.modules ? JSON.stringify([...file.modules]) : "");
	if (shared && key && !(script && needTree)) {
		const restored = unpackIndex(file, shared.cache.read(key), script);
		if (restored) {
			indexes.set(file, new WeakRef(restored));
			return restored;
		}
	}
	const result: ModuleIndex = { declarations: [], imports: new Map(), exports: new Map(), stars: [] };
	if (script) indexScript(file, result);
	else if (/\.(?:rs|pyi?|py3)$/i.test(file.path)) indexNative(file, result);
	indexes.set(file, new WeakRef(result));
	if (shared && key && (!script || result.tree)) {
		const packed = packIndex(result);
		if (packed) shared.cache.write(key, packed);
	}
	return result;
}

function nameOf(node: Node): string | undefined {
	if (node.type === "Identifier" || node.type === "JSXIdentifier") return node.name;
	if (node.type === "StringLiteral") return node.value;
	if (node.type === "PrivateName") return `#${node.id.name}`;
}

function indexScript(file: SourceFile, result: ModuleIndex): void {
	// The synchronous native line API cannot distinguish two declarations on
	// one line, or identify which name an import binds. Use the existing JS AST
	// for both, without putting the parser on the CLI startup path.
	const { parse }: typeof BabelParser = require("@babel/parser");
	const plugins: BabelParser.ParserPlugin[] = ["decorators-legacy", "explicitResourceManagement"];
	if (/\.[cm]?tsx?$/i.test(file.path)) plugins.push("typescript");
	if (!/\.[cm]?ts$/i.test(file.path)) plugins.push("jsx");
	try {
		result.tree = parse(file.text, {
			sourceType: "unambiguous",
			attachComment: false,
			errorRecovery: true,
			plugins,
		}).program;
	} catch (error) {
		if (!(error instanceof SyntaxError)) throw error;
		return;
	}
	for (const statement of result.tree.body) {
		if (statement.type === "ImportDeclaration") {
			for (const spec of statement.specifiers) {
				const name =
					spec.type === "ImportSpecifier"
						? nameOf(spec.imported)
						: spec.type === "ImportDefaultSpecifier"
							? "default"
							: "*";
				if (name)
					result.imports.set(spec.local.name, {
						name,
						source: statement.source.value,
						line: spec.local.loc!.start.line,
					});
			}
			continue;
		}
		if (statement.type === "ExportAllDeclaration") {
			result.stars.push(statement.source.value);
			continue;
		}
		const named = statement.type === "ExportNamedDeclaration";
		const defaultExport = statement.type === "ExportDefaultDeclaration";
		if (named) {
			for (const spec of statement.specifiers) {
				const exported = nameOf(spec.exported);
				const name =
					spec.type === "ExportSpecifier"
						? nameOf(spec.local)
						: spec.type === "ExportNamespaceSpecifier"
							? "*"
							: "default";
				if (exported && name)
					result.exports.set(exported, { name, source: statement.source?.value, line: spec.loc!.start.line });
			}
		}
		const node = named || defaultExport ? statement.declaration : statement;
		if (!node) continue;
		function add(id: Node, value: Node, kind: Declaration["kind"], body?: Node | null, owner?: string) {
			const local = id.type === "ExportDefaultDeclaration" ? "default" : nameOf(id);
			if (!local) return;
			const name = owner ? `${owner}.${local}` : local;
			const range = owner ? value.loc! : statement.loc!;
			const start = range.start.line;
			const end = range.end.line;
			const signatureEnd = body?.loc?.start.line ?? (kind === "function" ? end : start);
			const decl = { file, name, start, end, signatureEnd, kind };
			result.declarations.push(decl);
			const { line, column } = id.loc!.start;
			if (id.type !== "ExportDefaultDeclaration") positions.set(decl, { line, column: column + 1 });
			roots.set(decl, value);
			if (!owner && (named || defaultExport)) result.exports.set(defaultExport ? "default" : name, { name, line });
		}
		function variable(id: Node, value: Node, init?: Node | null, owner?: string) {
			if (init?.type === "ArrowFunctionExpression" || init?.type === "FunctionExpression") {
				add(id, value, "function", init.body, owner);
			} else {
				add(id, value, "constant", undefined, owner);
			}
		}
		switch (node.type) {
			case "VariableDeclaration":
				for (const item of node.declarations) variable(item.id, item, item.init);
				break;
			case "FunctionDeclaration":
			case "TSDeclareFunction":
				add(node.id ?? statement, node, "function", node.type === "FunctionDeclaration" ? node.body : null);
				break;
			case "ArrowFunctionExpression":
			case "FunctionExpression":
				add(statement, node, "function", node.body);
				break;
			case "TSInterfaceDeclaration":
			case "TSTypeAliasDeclaration":
			case "TSEnumDeclaration":
				add(node.id, node, "type", node.type === "TSInterfaceDeclaration" ? node.body : null);
				break;
			case "ClassDeclaration":
				add(node.id ?? statement, node, "class", node.body);
				for (const member of node.body.body) {
					if ("computed" in member && member.computed && member.key.type !== "StringLiteral") continue;
					if (
						member.type === "ClassMethod" ||
						member.type === "ClassPrivateMethod" ||
						member.type === "TSDeclareMethod"
					) {
						add(
							member.key,
							member,
							"function",
							member.type === "TSDeclareMethod" ? null : member.body,
							node.id?.name ?? "default",
						);
					} else if (member.type === "ClassProperty" || member.type === "ClassPrivateProperty") {
						variable(member.key, member, member.value, node.id?.name ?? "default");
					}
				}
				break;
			case "Identifier":
				if (defaultExport) result.exports.set("default", { name: node.name, line: node.loc!.start.line });
		}
	}
}

const rustHeader =
	/^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:unsafe|async|const|extern)\s+)*(fn|struct|enum|trait|union|type|const|static)\s+(?:mut\s+)?([\p{ID_Continue}]+)/u;
const pythonHeader =
	/^\s*(?:(?:async\s+)?(def|class|type)\s+([\p{ID_Continue}]+)|([\p{ID_Start}_][\p{ID_Continue}]*)(?=\s*(?::[^=]*)?=(?!=)))/u;

function indexNative(file: SourceFile, result: ModuleIndex): void {
	const rust = file.path.endsWith(".rs");
	const lines = file.text.split("\n");
	for (let i = 0; i < lines.length; i++) {
		const row = lines[i];
		const header = (rust ? rustHeader : pythonHeader).exec(row);
		const isImport = rust
			? /^\s*(?:pub(?:\([^)]*\))?\s+)?(?:use\s|mod\s+\w+;)/.test(row)
			: /^(?:from|import)\s/.test(row);
		if (!header && !isImport) continue;
		const line = i + 1;
		const chain = nodeChainAt({ path: file.path, code: file.text, line });
		if (!chain) continue;
		if (isImport) {
			const span = chain.find(
				n =>
					n.startLine === line &&
					/^(?:use_declaration|mod_item|import_statement|import_from_statement)$/.test(n.kind),
			);
			if (span) {
				nativeImport(file, result, lines.slice(i, span.endLine).join("\n").trimStart(), line, rust);
				i = span.endLine - 1;
			}
			continue;
		}
		if (
			!header ||
			chain.some(n => n.startLine < line && (n.kind === "function_definition" || n.kind === "function_item"))
		)
			continue;
		const span = chain.find(
			n =>
				n.startLine === line &&
				/^(?:function_definition|class_definition|assignment|type_alias_statement|(?:function|struct|enum|trait|union|type|static|const)_item)$/.test(
					n.kind,
				),
		);
		if (!span) continue;
		const enclosing = chain.find(
			n => n.startLine < line && /^(?:class_definition|impl_item|trait_item)$/.test(n.kind),
		);
		let owner: string | undefined;
		if (enclosing) {
			const head = lines[enclosing.startLine - 1];
			owner = /\bfor\s+([\w]+)/.exec(head)?.[1] ?? /\b(?:class|impl|trait)(?:<[^>]*>)?\s+([\w]+)/.exec(head)?.[1];
		}
		const local = header[2] ?? header[3];
		const name = owner ? `${owner}.${local}` : local;
		const keyword = header[1];
		let kind: Declaration["kind"] = "type";
		if (keyword === "fn" || keyword === "def") kind = "function";
		else if (keyword === "class") kind = "class";
		else if (!keyword || keyword === "const" || keyword === "static") kind = "constant";
		const start = chain.find(n => n.kind === "decorated_definition" && n.endLine === span.endLine)?.startLine ?? line;
		const end = span.endLine;
		let signatureEnd = line;
		if (kind === "function" || kind === "class") {
			while (
				signatureEnd < end &&
				!(rust ? lines[signatureEnd - 1].includes("{") : /:\s*(?:#.*)?$/.test(lines[signatureEnd - 1]))
			)
				signatureEnd++;
		}
		const decl: Declaration = { file, name, kind, start, end, signatureEnd };
		result.declarations.push(decl);
		positions.set(decl, { line, column: header[0].length - local.length + 1 });
		if (!owner) result.exports.set(name, { name, line });
		// Method bodies can contain thousands of candidate-looking assignments.
		// They are not module bindings, so don't send the file to N-API for each.
		if (kind !== "class" && keyword !== "trait") i = end - 1;
	}
}

function normalize(path: string): string {
	return posix.normalize(path.replaceAll("\\", "/"));
}

export function resolveTarget(graph: SourceGraph, target: string, file?: string, line?: number): Declaration {
	const path = graph.files.get(normalize(target));
	const scoped = file ? graph.files.get(normalize(file)) : path;
	if (file && !scoped) throw new ToolError(`File not found in source graph: ${file}`);
	if (path && path !== scoped) throw new ToolError(`Target ${target} does not match file ${file}.`);
	if (path && line === undefined) {
		const end = Math.max(1, countNewlines(path.text) + (path.text.endsWith("\n") ? 0 : 1));
		return { file: path, name: "", start: 1, end, signatureEnd: 1, kind: "other" };
	}
	const name = target.replaceAll("::", ".");
	const leaf = name.slice(name.lastIndexOf(".") + 1);
	const owner = name === leaf ? undefined : name.slice(0, name.lastIndexOf("."));
	// Check for a possible declaration header before touching either parser. In
	// particular a call like obj.prompt() isn't a reason to parse a whole file.
	const escaped = RegExp.escape(leaf);
	const candidate = scoped
		? undefined
		: new RegExp(
				`\\b(?:class|function|const|let|var|type|interface|enum|struct|trait|union|static|fn|def|export)(?:\\s+|\\s*\\*\\s*)${escaped}(?![\\w$])` +
					`|(?:^|[;{},])[\\t ]*(?:(?:public|private|protected|static|override|abstract|async|readonly|get|set)\\s+)*\\*?["']?${escaped}["']?\\s*[?!(<:=]`,
				"m",
			);
	const choices: Declaration[] = [];
	for (const source of scoped ? [scoped] : graph.files.values()) {
		if (
			candidate &&
			(!source.text.includes(leaf) || (owner && !source.text.includes(owner)) || !candidate.test(source.text))
		)
			continue;
		for (const decl of index(source).declarations) {
			if (!path && decl.name !== name && (owner || !decl.name.endsWith(`.${leaf}`))) continue;
			if (line !== undefined && (line < decl.start || line > decl.end)) continue;
			choices.push(decl);
		}
		if (choices.length > 8) break;
	}
	const matches = path ? choices.filter(d => !choices.some(m => m.name.startsWith(`${d.name}.`))) : choices;
	if (matches.length === 1) return matches[0];
	if (!matches.length)
		throw new ToolError(
			`No declaration found for ${target}${file ? ` in ${file}` : ""}${line === undefined ? "" : ` at line ${line}`}.`,
		);
	const options = matches
		.slice(0, 8)
		.map(d => `${d.file.path}:${d.start} ${d.name}`)
		.join("\n");
	throw new ToolError(
		`Ambiguous target ${target}; specify a file, qualified name or line:\n${options}${matches.length > 8 ? "\n…" : ""}`,
	);
}

function nativeImport(file: SourceFile, result: ModuleIndex, text: string, line: number, rust: boolean): void {
	let offset = 0;
	function record(specifier: string, alias?: string, base?: string) {
		const raw = specifier.replace(/^mod /, "");
		const original = raw.slice(raw.lastIndexOf(rust ? ":" : ".") + 1);
		const namespace = rust
			? specifier.startsWith("mod ") || posix.basename(file.modules?.get(raw) ?? "", ".rs") === original
			: !base || file.modules?.has(raw);
		const source = namespace || rust ? raw : base!;
		if (original === "*") {
			result.stars.push(source);
			return;
		}
		const local = alias ?? (rust || base ? original : raw.split(".")[0]);
		const position = text.indexOf(local, offset);
		if (position >= 0) {
			line += countNewlines(text.slice(offset, position));
			offset = position + local.length;
		}
		const binding = { name: namespace ? "*" : original, source, line };
		result.imports.set(local, binding);
		if (!rust || /^pub\b/.test(text)) result.exports.set(local, binding);
	}
	if (rust) rustImports(text, record);
	else pythonImports(text, record);
}

function isNode(value: unknown): value is Node {
	return value !== null && typeof value === "object" && "type" in value && typeof value.type === "string";
}

function bind(pattern: Node | null | undefined, names: Set<string>): void {
	if (!pattern) return;
	switch (pattern.type) {
		case "Identifier":
			names.add(pattern.name);
			break;
		case "TSParameterProperty":
			bind(pattern.parameter, names);
			break;
		case "AssignmentPattern":
			bind(pattern.left, names);
			break;
		case "RestElement":
			bind(pattern.argument, names);
			break;
		case "ArrayPattern":
			for (const element of pattern.elements) bind(element, names);
			break;
		case "ObjectPattern":
			for (const prop of pattern.properties) bind(prop.type === "ObjectProperty" ? prop.value : prop, names);
			break;
		case "VariableDeclaration":
			for (const item of pattern.declarations) bind(item.id, names);
	}
}

/** Visit free uses relative to the module, not labels, keys or shadowed locals.
 * Keep the receiver on member access: a literal `value.size` cannot use a
 * module binding named `size`, but `api.size` may use a namespace import. */
export function scriptUses(root: Node, accept: (name: string, node: Node, member?: string) => void): void {
	const scopes: Set<string>[] = [];
	function use(name: string, node: Node, member?: string) {
		for (const scope of scopes) if (scope.has(name)) return;
		accept(name, node, member);
	}
	function visit(node: Node, binding = false) {
		switch (node.type) {
			case "ImportDeclaration":
			case "ExportAllDeclaration":
			case "ExportSpecifier":
			case "ExportNamespaceSpecifier":
			case "ExportDefaultSpecifier":
			case "MetaProperty":
			case "PrivateName":
				return;
			case "Identifier":
				if (!binding) use(node.name, node);
				if (node.typeAnnotation) visit(node.typeAnnotation);
				for (const decorator of node.decorators ?? []) visit(decorator);
				return;
			case "JSXIdentifier":
				if (!binding && /^[A-Z_$]/.test(node.name)) use(node.name, node);
				return;
			case "MemberExpression":
			case "OptionalMemberExpression":
			case "JSXMemberExpression":
			case "TSQualifiedName": {
				const object = node.type === "TSQualifiedName" ? node.left : node.object;
				const property = node.type === "TSQualifiedName" ? node.right : node.property;
				const computed = "computed" in node && node.computed;
				const member = !computed || property.type === "StringLiteral" ? nameOf(property) : undefined;
				const name =
					object.type === "ThisExpression" ? "this" : object.type === "StringLiteral" ? undefined : nameOf(object);
				if (name && member) use(name, object, member);
				else {
					visit(object);
					if (computed) visit(property);
				}
				return;
			}
		}
		let scope: Set<string> | undefined;
		if (node.type === "BlockStatement" || node.type === "StaticBlock") {
			scope = new Set();
			for (const statement of node.body) {
				if (statement.type === "VariableDeclaration") bind(statement, scope);
				else if ("id" in statement) bind(statement.id, scope);
			}
		} else if (
			"params" in node &&
			node.type !== "TSTypeParameterInstantiation" &&
			node.type !== "TypeParameterInstantiation"
		) {
			scope = new Set();
			for (const param of node.params) bind(param, scope);
			if (node.type === "FunctionExpression") bind(node.id, scope);
		} else if (node.type === "CatchClause") {
			scope = new Set();
			bind(node.param, scope);
		} else if (node.type === "ForOfStatement" || node.type === "ForInStatement" || node.type === "ForStatement") {
			const init = node.type === "ForStatement" ? node.init : node.left;
			if (init?.type === "VariableDeclaration") {
				scope = new Set();
				bind(init, scope);
			}
		}
		if ("typeParameters" in node && node.typeParameters?.type === "TSTypeParameterDeclaration") {
			scope ??= new Set();
			for (const param of node.typeParameters.params) scope.add(param.name);
		}
		if (scope) scopes.push(scope);
		for (const key in node) {
			if (key === "loc" || key === "extra" || key === "label" || key === "type") continue;
			if (key === "key" && !("computed" in node && node.computed)) continue;
			if (key === "name" && node.type === "JSXAttribute") continue;
			const child: unknown = node[key as keyof Node];
			const binds =
				key === "id" ||
				key === "param" ||
				key === "parameters" ||
				(key === "params" &&
					node.type !== "TSTypeParameterInstantiation" &&
					node.type !== "TypeParameterInstantiation");
			if (Array.isArray(child)) {
				for (const item of child) if (isNode(item)) visit(item, binds);
			} else if (isNode(child)) {
				visit(child, binds);
			}
		}
		if (scope) scopes.pop();
	}
	visit(root);
}

export function importFile(graph: SourceGraph, file: SourceFile, source: string): SourceFile | undefined {
	if (file.modules) {
		const resolved = file.modules.get(source);
		return resolved ? graph.files.get(resolved) : undefined;
	}
	if (!file.imports.length) return;
	// A snapshot may provide only canonical edges. Use the graph resolver on
	// those admitted files, never a workspace-wide basename or symbol search.
	const edges = new Map<string, SourceFile>();
	for (const path of file.imports) {
		const dependency = graph.files.get(path);
		if (dependency) edges.set(path, dependency);
	}
	const path = new ImportResolver(edges).resolve(file.path, [source]).get(source);
	return path ? edges.get(path) : undefined;
}

function nativeUses(decl: Declaration, accept: (name: string, member?: string) => void): void {
	const rust = decl.file.path.endsWith(".rs");
	const text = decl.file.text
		.split("\n")
		.slice(decl.start - 1, decl.end)
		.join("\n");
	const clean = rust
		? text.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'/g, " ")
		: text.replace(/#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/g, " ");
	const shadowed = new Set<string>();
	if (decl.kind === "function") {
		const params = /\(([^)]*)\)/.exec(clean)?.[1] ?? "";
		for (const part of params.split(",")) {
			const name = /^\s*(?:mut\s+)?([_\p{ID_Start}][\p{ID_Continue}]*)/u.exec(part)?.[1];
			if (name) shadowed.add(name);
		}
	}
	for (const local of clean.matchAll(rust ? /\blet\s+(?:mut\s+)?(\w+)/g : /^\s*(\w+)\s*=(?!=)/gm))
		shadowed.add(local[1]);
	const identifier =
		/(?<![.\p{ID_Continue}])([_\p{ID_Start}][\p{ID_Continue}]*)(?:\s*(?:\.|::)\s*([_\p{ID_Start}][\p{ID_Continue}]*))?/gu;
	for (const match of clean.matchAll(identifier)) {
		const [, name, member] = match;
		if (member && (name === "self" || name === "Self" || name === "cls")) accept("this", member);
		else if (!shadowed.has(name)) accept(name, member);
	}
}

/** Resolve only lexical uses and declared import edges. Export-star cycles
 * terminate on (module, name), and competing star exports are not guessed. */
export function dependencies(graph: SourceGraph, decl: Declaration): Declaration[] {
	const found = new Set<Declaration>();
	const file = decl.file;
	const owner = decl.name.split(".")[0];
	const module = index(file, true);
	const seen = new Set<string>();
	function local(source: SourceFile, name: string, member?: string): Declaration | undefined {
		const info = index(source);
		if (member) {
			const qualified = `${name}.${member}`;
			const method = info.declarations.find(d => d.name === qualified);
			if (method) return method;
		}
		const own = info.declarations.find(d => d.name === name);
		if (own) return own;
		const imported = info.imports.get(name);
		if (imported) return follow(source, imported, member);
		if (source === file && /\.(?:rs|pyi?|py3)$/.test(source.path)) return stars(source, name, member);
	}
	function follow(source: SourceFile, binding: Binding, member?: string): Declaration | undefined {
		if (!binding.source) return local(source, binding.name, member);
		const next = importFile(graph, source, binding.source);
		if (!next) return;
		if (binding.name === "*") return member ? exported(next, member) : undefined;
		return exported(next, binding.name, member);
	}
	function stars(source: SourceFile, name: string, member?: string): Declaration | undefined {
		if (name === "default") return;
		let result: Declaration | undefined;
		for (const path of index(source).stars) {
			const next = importFile(graph, source, path);
			if (!next) continue;
			const candidate = exported(next, name, member);
			if (!candidate) continue;
			if (result && result !== candidate) return;
			result = candidate;
		}
		return result;
	}
	function exported(source: SourceFile, name: string, member?: string): Declaration | undefined {
		const key = `${source.path}\0${name}\0${member ?? ""}`;
		if (seen.has(key)) return;
		seen.add(key);
		if (!source.text.includes(name) && !/\bexport\s+(?:type\s+)?\*|\b(?:use|import)\s+[^;\n]*\*/.test(source.text))
			return;
		const binding = index(source).exports.get(name);
		return binding ? follow(source, binding, member) : stars(source, name, member);
	}
	function add(name: string, member?: string) {
		if (name === "this") {
			if (!member || !decl.name.includes(".")) return;
			name = owner;
		}
		const key = `\0${name}\0${member ?? ""}`;
		if (seen.has(key)) return;
		seen.add(key);
		const dep = local(file, name, member);
		if (!dep) return;
		if (
			dep.file === file &&
			(!decl.name || dep.name === decl.name || dep.name === owner || dep.name.startsWith(`${decl.name}.`))
		)
			return;
		found.add(dep);
	}
	const root = decl.name ? declarationRoot(decl) : module.tree;
	if (root) scriptUses(root, (name, _node, member) => add(name, member));
	else if (!module.tree) nativeUses(decl, add);
	return [...found];
}
