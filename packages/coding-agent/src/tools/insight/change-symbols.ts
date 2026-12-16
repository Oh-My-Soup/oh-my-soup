import { countNewlines } from "@oh-my-soup/pi-utils";
import type { DraftChange } from "../../commit/selective/draft";
import { normalizeToLF } from "../../edit/normalize";
import { safeSourcePath, type SourceFile } from "./graph";
import { bindings, type Declaration, declarationPosition, declarationRoot, program } from "./symbols";

const MAX_SOURCE_CHARS = 512 * 1024;
const MAX_DECLARATIONS = 4096;
// Native indexing crosses the JS boundary with the source for each candidate row.
const MAX_NATIVE_ROWS = 4096;
const IDENTIFIER = /^[$_\p{ID_Start}][$\p{ID_Continue}]*(?:\.#?[$_\p{ID_Start}][$\p{ID_Continue}]*)*$/u;

interface SymbolInfo {
	kind: Declaration["kind"];
	line: number;
	exported: boolean;
	parts: string[];
}

function snapshot(path: string, source: string | null, script: boolean): Map<string, SymbolInfo> | undefined {
	const symbols = new Map<string, SymbolInfo>();
	if (!source) return symbols;
	const text = normalizeToLF(source);
	if (!script && countNewlines(text) >= MAX_NATIVE_ROWS) return;
	const file: SourceFile = { path, text, imports: [], test: false };
	const index = bindings(file);
	// A failed parse must not turn the other snapshot into a list of additions or deletions.
	if (index.declarations.length > MAX_DECLARATIONS || (script && !program(file))) return;
	const lines = script ? undefined : text.split("\n");
	for (const decl of index.declarations) {
		const { name, kind } = decl;
		if (name.length > 160 || !IDENTIFIER.test(name)) continue;
		let part: string;
		if (lines) {
			const end = kind === "class" ? decl.signatureEnd : decl.end;
			part = lines.slice(decl.start - 1, end).join("\n");
		} else {
			const node = declarationRoot(decl);
			if (!node || node.start == null || node.end == null) return;
			if ("key" in node && node.key?.type === "StringLiteral") continue;
			// Exact offsets distinguish siblings on the same line. Members have their own
			// evidence; comparing the entire class would also blame it for every method edit.
			const end = node.type === "ClassDeclaration" ? node.body.start : node.end;
			if (end == null) return;
			part = text.slice(node.start, end);
		}
		const previous = symbols.get(name);
		// Overloads and get/set pairs share a public name. Preserve every declaration.
		if (previous) previous.parts.push(part);
		else {
			symbols.set(name, {
				kind,
				line: declarationPosition(decl)?.line ?? decl.start,
				exported: index.exports.has(name) || index.exports.get("default")?.name === name,
				parts: [part],
			});
		}
	}
	return symbols;
}

/** Compare declarations by qualified name and content, never by absolute line offset.
 * Additions and modifications point into the worktree; deletions point into HEAD. */
export function changedSymbols(file: DraftChange): string[] {
	const { path, head, work } = file;
	if (file.whole || head === work || !safeSourcePath(path) || /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u.test(path)) return [];
	const script = /\.[cm]?[jt]sx?$/i.test(path);
	if (!script && !/\.(?:rs|pyi?|py3)$/.test(path)) return [];
	if ((head?.length ?? 0) > MAX_SOURCE_CHARS || (work?.length ?? 0) > MAX_SOURCE_CHARS) return [];
	let before: Map<string, SymbolInfo> | undefined;
	let after: Map<string, SymbolInfo> | undefined;
	try {
		before = snapshot(path, head, script);
		if (!before) return [];
		after = snapshot(path, work, script);
		if (!after) return [];
	} catch (error) {
		// Extremely deep syntax can exceed the parser stack even below the size limit.
		if (error instanceof RangeError) return [];
		throw error;
	}
	const changes: { line: number; text: string }[] = [];
	for (const [name, current] of after) {
		const prior = before.get(name);
		if (
			prior &&
			prior.kind === current.kind &&
			prior.exported === current.exported &&
			prior.parts.length === current.parts.length &&
			prior.parts.every((part, i) => part === current.parts[i])
		)
			continue;
		const { kind, line } = current;
		changes.push({ line, text: `${prior ? "~" : "+"} ${kind} ${name} ${path}:${line}` });
	}
	for (const [name, { kind, line }] of before) {
		if (!after.has(name)) changes.push({ line, text: `- ${kind} ${name} ${path}:${line}` });
	}
	changes.sort((a, b) => a.line - b.line || a.text.localeCompare(b.text));
	return changes.map(change => change.text);
}
