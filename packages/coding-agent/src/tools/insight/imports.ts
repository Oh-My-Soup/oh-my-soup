import * as path from "node:path";
import type { ParserPlugin } from "@babel/parser";
import type { Node } from "@babel/types";
import { astMatch } from "@oh-my-soup/pi-natives";
import { isRecord } from "@oh-my-soup/pi-utils";
import { loadBabelParser } from "../../eval/js/shared/rewrite-imports";
import { throwIfAborted } from "../tool-errors";

const { basename, dirname, extname, join } = path.posix;
const MAX_IMPORTS = 1024;
const MAX_SPECIFIER = 1024;
const scanners = new Map<Bun.JavaScriptLoader, Bun.Transpiler>();

export interface ImportScan {
	specifiers: readonly string[];
	incomplete: boolean;
}

// Expose type-only declarations and inline specifiers to Bun as value imports.
// Leave `export type T = ...`, `import type from ...` and `{ type as T }` alone.
const TYPE_MODIFIER =
	/(\b(?:import|export)\s+)type(?=\s*[{*]|\s+[\w$]+\s+from\b)|([,{]\s*)type(?=\s+(?!as\b)[\w$]+\s*(?:[,}]|as\b))/g;

function scriptImports(scanner: Bun.Transpiler, source: string, typed: boolean) {
	if (!typed) return scanner.scanImports(source);
	// Replace only letters with whitespace, never delimiters. Bun still decides
	// what's code. A vertical tab in a returned path could mean we edited a literal.
	const rewritten = source.replace(TYPE_MODIFIER, "$1$2\v");
	if (rewritten !== source) {
		try {
			const entries = scanner.scanImports(rewritten);
			if (!entries.some(entry => entry.path.includes("\v"))) return entries;
		} catch {
			// A type binding may conflict with a value binding after rewriting.
		}
	}
	return scanner.scanImports(source);
}

function addScriptImport(names: Set<string>, name: string): void {
	if (names.size === MAX_IMPORTS && !names.has(name)) throw new RangeError("Import count limit");
	names.add(name);
}

function isNode(value: unknown): value is Node {
	return isRecord(value) && typeof value.type === "string";
}

function collectScriptCalls(node: Node, names: Set<string>): void {
	let specifier: Node | undefined;
	if (node.type === "ImportExpression") specifier = node.source;
	else if (node.type === "TSExternalModuleReference") specifier = node.expression;
	else if (node.type === "CallExpression") {
		const { callee } = node;
		if (
			(callee.type === "Identifier" && callee.name === "require") ||
			(callee.type === "MemberExpression" &&
				!callee.computed &&
				callee.object.type === "Identifier" &&
				callee.object.name === "require" &&
				callee.property.type === "Identifier" &&
				callee.property.name === "resolve")
		) {
			specifier = node.arguments[0];
		}
	}
	if (specifier?.type === "StringLiteral") addScriptImport(names, specifier.value);
	else if (specifier?.type === "TemplateLiteral" && !specifier.expressions.length) {
		const value = specifier.quasis[0]?.value.cooked;
		if (value != null) addScriptImport(names, value);
	}
	for (const key in node) {
		if (key === "loc" || key === "extra") continue;
		const child: unknown = node[key as keyof Node];
		if (Array.isArray(child)) {
			for (const item of child) if (isNode(item)) collectScriptCalls(item, names);
		} else if (isNode(child)) {
			collectScriptCalls(child, names);
		}
	}
}

async function parseScriptImports(
	source: string,
	loader: Bun.JavaScriptLoader,
	names: Set<string>,
	includeCalls: boolean,
): Promise<void> {
	const { parse } = await loadBabelParser();
	const plugins: ParserPlugin[] = ["decorators-legacy", "explicitResourceManagement"];
	if (loader !== "jsx") plugins.push("typescript");
	if (loader !== "ts") plugins.push("jsx");
	// Never turn error-recovered nodes into evidence. Parse the original syntax,
	// not the type modifier rewrite used by the fast path.
	const { program } = parse(source, {
		sourceType: "unambiguous",
		plugins,
		attachComment: false,
		createImportExpressions: true,
	});
	for (const node of program.body) {
		if (
			node.type === "ImportDeclaration" ||
			node.type === "ExportNamedDeclaration" ||
			node.type === "ExportAllDeclaration"
		) {
			if (node.source) addScriptImport(names, node.source.value);
		}
	}
	if (includeCalls) collectScriptCalls(program, names);
}

async function scanScript(file: string, text: string, names: Set<string>): Promise<void> {
	const typed = /\.[cm]?tsx?$/.test(file);
	const loader = typed ? (file.endsWith("x") ? "tsx" : "ts") : "jsx";
	let scanner = scanners.get(loader);
	if (!scanner) {
		scanner = new Bun.Transpiler({ loader, tsconfig: { compilerOptions: { importsNotUsedAsValues: "preserve" } } });
		scanners.set(loader, scanner);
	}
	// Bun's fast scanner rejects hashbangs. Keep the line terminator and never
	// strip a misplaced hashbang or text inside the script.
	const source = text.startsWith("#!") ? text.replace(/^#!.*/, "") : text;
	let entries: Bun.Import[];
	try {
		entries = scriptImports(scanner, source, typed);
	} catch {
		return parseScriptImports(source, loader, names, true);
	}
	for (const entry of entries) addScriptImport(names, entry.path);
	if (!typed) return;
	// Comments between tokens, escapes and unusual bindings can defeat the fast
	// path. A missing literal is only a reason to parse, never an edge itself.
	for (const match of source.matchAll(/\bfrom\s*(?:\/[*/]|["']([^"'\\\r\n]*)["']|["'])/g)) {
		if (match[1] !== undefined && names.has(match[1])) continue;
		return parseScriptImports(source, loader, names, false);
	}
}

export function pythonImports(statement: string, add: (source: string, alias?: string, base?: string) => void): void {
	const text = statement.replace(/#.*|\\\n/g, "").replace(/[()]/g, "");
	const [from, imports] = text.split(/\bimport\b/);
	if (!imports) return;
	const base = from!
		.trim()
		.replace(/^from\s*/, "")
		.replaceAll(/\s/g, "");
	for (const entry of imports.split(",")) {
		const [name, alias] = entry.trim().split(/\s+as\s+/, 2);
		if (!name) continue;
		// `from pkg import child` can refer to a child module or to a name
		// defined in pkg/__init__.py. Preserve both when both files exist.
		add(base && !base.endsWith(".") ? `${base}.${name}` : base + name, alias, base || undefined);
	}
}

export function rustImports(statement: string, add: (source: string, alias?: string) => void): void {
	const text = statement
		.replace(/\/\/.*|\/\*[\s\S]*?\*\//g, "")
		.trim()
		.replace(/^pub(?:\([^)]*\))?\s*/, "");
	if (/^mod\s/.test(text)) {
		add(`mod ${text.slice(4, -1).trim()}`);
		return;
	}
	// Flatten nested use trees, e.g. crate::{a::X, b::{Y, Z as W}}.
	let prefix = "";
	const parents: string[] = [];
	for (const match of text.slice(3).matchAll(/([^{};,]*)([{};,]|$)/gy)) {
		const [item, alias] = match[1]!.trim().split(/\s+as\s+/, 2);
		const part = item!.replaceAll(/\s/g, "").replaceAll("r#", "");
		if (match[2] === "{") {
			parents.push(prefix);
			prefix += part;
			if (prefix.length > MAX_SPECIFIER) throw new RangeError("Long Rust import path");
		} else {
			if (part) add(prefix + part, alias);
			if (match[2] === "}") prefix = parents.pop() ?? "";
		}
	}
}

const RUST_PATTERNS = ["use $A;", "mod $A;", "pub use $A;", "pub mod $A;", "pub($V) use $A;", "pub($V) mod $A;"];
const PYTHON_PATTERNS = ["import $$$NAMES", "from $MOD import $$$NAMES"];

/** Parse once per content change, independently of the workspace's current file set. */
export async function scanImports(file: string, source: string, signal?: AbortSignal): Promise<ImportScan> {
	const names = new Set<string>();
	let incomplete = false;
	try {
		const rust = file.endsWith(".rs");
		if (rust || /\.pyi?$/.test(file)) {
			const result = await astMatch({
				source,
				lang: rust ? "rust" : "python",
				patterns: rust ? RUST_PATTERNS : PYTHON_PATTERNS,
				limit: MAX_IMPORTS,
				signal,
			});
			incomplete = result.limitReached || !!result.parseErrors?.length;
			const add = (name: string, _alias?: string, base?: string) => {
				if (names.size >= MAX_IMPORTS) throw new RangeError("Import count limit");
				if (base) names.add(base);
				names.add(name);
			};
			for (const { text } of result.matches) {
				if (rust) rustImports(text, add);
				else pythonImports(text, add);
			}
		} else if (/\b(?:import|from|require)\b/.test(source)) {
			await scanScript(file, source, names);
		}
	} catch {
		throwIfAborted(signal);
		incomplete = true;
	}
	const specifiers: string[] = [];
	for (const name of names) {
		if (name.length > MAX_SPECIFIER || specifiers.length === MAX_IMPORTS) incomplete = true;
		else specifiers.push(name);
	}
	return { specifiers, incomplete };
}

type Files = ReadonlyMap<string, { text: string }>;
interface Package {
	dir: string;
	manifest: Record<string, unknown>;
}

const EXTENSIONS = [".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".d.ts"];

/** Select the most specific matching wildcard after trying the exact key. */
function mapping(table: Record<string, unknown>, key: string): [unknown, string] | undefined {
	if (Object.hasOwn(table, key)) return [table[key], ""];
	let best = -1;
	let result: [unknown, string] | undefined;
	for (const pattern in table) {
		const star = pattern.indexOf("*");
		if (star <= best || !key.startsWith(pattern.slice(0, star)) || !key.endsWith(pattern.slice(star + 1))) continue;
		best = star;
		result = [table[pattern], key.slice(star, key.length - pattern.length + star + 1)];
	}
	return result;
}

function* ancestors(file: string): Generator<string> {
	let dir = dirname(file);
	while (true) {
		yield dir;
		if (dir === ".") return;
		dir = dirname(dir);
	}
}

/** Resolution is purely against the admitted files. Never ask the runtime to
 * resolve a specifier: it could read a parent workspace, load plugins, or hit the network. */
export class ImportResolver {
	readonly #packages = new Map<string, Package>();
	readonly #tsconfigs = new Map<string, Record<string, unknown>>();
	readonly #crates = new Map<string, string>();
	readonly #files: Files;
	invalidManifests = 0;

	constructor(files: Files) {
		this.#files = files;
		for (const [file, { text }] of files) {
			const name = basename(file);
			const dir = dirname(file);
			try {
				if (name === "Cargo.toml") {
					const cargo = Bun.TOML.parse(text);
					if (isRecord(cargo) && isRecord(cargo.package) && typeof cargo.package.name === "string") {
						this.#crates.set(cargo.package.name.replaceAll("-", "_"), join(dir, "src"));
					}
				} else if (name === "package.json") {
					const manifest: unknown = JSON.parse(text);
					if (isRecord(manifest) && typeof manifest.name === "string") {
						this.#packages.set(manifest.name, { dir, manifest });
					}
				} else if (name === "tsconfig.json") {
					const config: unknown = Bun.JSON5.parse(text);
					if (isRecord(config) && isRecord(config.compilerOptions)) {
						this.#tsconfigs.set(dir, config.compilerOptions);
					}
				}
			} catch {
				this.invalidManifests++;
			}
		}
	}

	/** Ordered candidates for both indexed resolution and bounded, permission-checked probes. */
	static *scriptCandidates(base: string): Generator<string> {
		yield base;
		const ext = extname(base);
		if (/^\.[cm]?jsx?$/.test(ext)) {
			const stem = base.slice(0, -ext.length);
			const target = stem + ext.replace("j", "t");
			yield target;
			if (ext === ".js") yield `${stem}.tsx`;
			yield `${stem}.d.ts`;
		}
		for (const suffix of EXTENSIONS) yield base + suffix;
		const index = join(base, "index");
		for (const suffix of EXTENSIONS) yield index + suffix;
	}

	#script(base: string): string | undefined {
		for (const file of ImportResolver.scriptCandidates(base)) if (this.#files.has(file)) return file;
	}

	#target(dir: string, value: unknown, star: string, depth = 0): string | undefined {
		if (typeof value === "string")
			return this.#script(
				join(
					dir,
					value.replace("*", () => star),
				),
			);
		if (depth > 5) return;
		if (Array.isArray(value)) {
			for (const option of value) {
				const found = this.#target(dir, option, star, depth + 1);
				if (found) return found;
			}
		} else if (isRecord(value)) {
			for (const key of ["source", "bun", "import", "default", "require", "types"]) {
				const found = this.#target(dir, value[key], star, depth + 1);
				if (found) return found;
			}
		}
	}

	#javascript(file: string, spec: string): string | undefined {
		if (spec.startsWith(".")) return this.#script(join(dirname(file), spec));
		if (spec.includes(":")) return;
		for (const dir of ancestors(file)) {
			const options = this.#tsconfigs.get(dir);
			if (!options) continue;
			const base = typeof options.baseUrl === "string" ? join(dir, options.baseUrl) : dir;
			const match = isRecord(options.paths) && mapping(options.paths, spec);
			const alias = match && this.#target(base, ...match);
			if (alias) return alias;
			if (typeof options.baseUrl === "string") {
				const found = this.#script(join(base, spec));
				if (found) return found;
			}
			break;
		}
		const name = spec.split("/", spec.startsWith("@") ? 2 : 1).join("/");
		const pkg = this.#packages.get(name);
		if (!pkg) return;
		const { manifest, dir } = pkg;
		const sub = spec.slice(name.length + 1);
		const exports = manifest.exports;
		const match = isRecord(exports) && mapping(exports, sub ? `./${sub}` : ".");
		const mapped = match && this.#target(dir, ...match);
		if (mapped) return mapped;
		if (!sub) {
			for (const entry of [exports, manifest.source, manifest.module, manifest.main, manifest.types]) {
				const found = this.#target(dir, entry, "");
				if (found) return found;
			}
		}
		return this.#script(join(dir, sub)) ?? this.#script(join(dir, "src", sub));
	}

	#python(file: string, spec: string): string | undefined {
		const dots = /^\.+/.exec(spec)?.[0].length ?? 0;
		const module = spec.slice(dots).replaceAll(".", "/");
		const roots = [".", "src"];
		if (dots > 0) {
			roots.length = 0;
			roots.push(join(dirname(file), "../".repeat(dots - 1)));
		} else {
			for (const dir of ancestors(file)) {
				if (this.#files.has(join(dir, "pyproject.toml"))) {
					if (dir !== ".") roots.unshift(dir, join(dir, "src"));
					break;
				}
			}
		}
		for (const dir of roots) {
			const base = join(dir, module);
			for (const ext of [".py", ".pyi"]) {
				if (module && this.#files.has(base + ext)) return base + ext;
				const init = join(base, `__init__${ext}`);
				if (this.#files.has(init)) return init;
			}
		}
	}

	#rust(file: string, spec: string): string | undefined {
		const parent = dirname(file);
		const local = /^(?:mod|lib|main)\.rs$/.test(basename(file)) ? parent : file.slice(0, -3);
		const declaration = spec.startsWith("mod ");
		const parts = (declaration ? spec.slice(4) : spec).split("::");
		let base = local;
		if (!declaration && parts[0] !== "self" && parts[0] !== "super") {
			const external = this.#crates.get(parts[0]!);
			if (external) {
				base = external;
				parts.shift();
			} else {
				base = parent;
				for (const dir of ancestors(file)) {
					if (this.#files.has(join(dir, "lib.rs")) || this.#files.has(join(dir, "main.rs"))) {
						base = dir;
						break;
					}
				}
				if (parts[0] === "crate") parts.shift();
			}
		}
		while (parts[0] === "self" || parts[0] === "super") if (parts.shift() === "super") base = dirname(base);
		// The last component of a use can name a symbol rather than a module.
		for (let i = 0; i <= (declaration ? 0 : 1); i++) {
			const module = join(base, ...parts);
			const candidates = parts.length
				? [`${module}.rs`, join(module, "mod.rs")]
				: [join(base, "lib.rs"), join(base, "mod.rs"), `${base}.rs`, join(base, "main.rs")];
			for (const name of candidates) {
				if (this.#files.has(name)) return name;
			}
			if (parts.length < 2 && !/^(?:crate|self|super)::/.test(spec) && !this.#crates.has(spec.split("::", 1)[0]!)) {
				break;
			}
			parts.pop();
		}
	}

	resolve(file: string, specifiers: readonly string[]): Map<string, string> {
		const modules = new Map<string, string>();
		for (const spec of specifiers) {
			const target = file.endsWith(".rs")
				? this.#rust(file, spec)
				: /\.pyi?$/.test(file)
					? this.#python(file, spec)
					: this.#javascript(file, spec);
			if (target && target !== file) modules.set(spec.startsWith("mod ") ? spec.slice(4) : spec, target);
		}
		return modules;
	}
}
