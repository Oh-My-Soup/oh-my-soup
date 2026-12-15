import * as fs from "node:fs/promises";
import * as path from "node:path";
import { FileType, listWorkspace } from "@oh-my-soup/pi-natives";
import { isStatOutsideRacyWindow } from "@oh-my-soup/pi-utils/fs-stat";
import { EXCLUDED_LOCK_FILES } from "../../commit/agentic/lock-files";
import { normalizeToLF } from "../../edit/normalize";
import type { ToolSession } from "../index";
import { eligibleFile } from "../jfind/tree";
import { getReadTextFileBridge } from "../read-summary";
import { throwIfAborted, ToolError } from "../tool-errors";
import { getToolConversationState, type ToolConversationState } from "../tool-state";
import { ImportResolver, type ImportScan, scanImports } from "./imports";

export interface SourceFile {
	path: string;
	text: string;
	imports: readonly string[];
	modules?: ReadonlyMap<string, string>;
	test: boolean;
}

export interface SourceGraph {
	files: ReadonlyMap<string, SourceFile>;
	consumers: ReadonlyMap<string, readonly string[]>;
	gaps: readonly string[];
	revision: string;
	/** True if inputs were missed, independently of static import resolution. */
	revisionIncomplete?: boolean;
}

const MAX_DEPTH = 32;
const MAX_FILES = 16_000;
const MAX_BYTES = 192 * 1024 * 1024;
const MAX_FILE_BYTES = 2 * 1024 * 1024;
const MAX_LOCK_BYTES = 16 * 1024 * 1024;
const MAX_SPECIFIERS = 300_000;
const READ_CONCURRENCY = 16;
const IMPORT_LIMIT_GAP = `Import limit (${MAX_SPECIFIERS}) reached`;
const SOURCE = /\.(?:[cm]?[jt]sx?|pyi?|rs)$/;
const MANIFEST = /^(?:package\.json|tsconfig(?:\.[^.]+)*\.json|Cargo\.toml|pyproject\.toml)$/;
const SENSITIVE =
	/(?:^|\/)(?:secrets?|credentials?|client[_-]secret|service[_-]account|id_(?:rsa|dsa|ecdsa|ed25519))(?:[./]|$)/i;
const TEST = /(?:^|\/)(?:__tests__|tests?|specs?)\/|(?:^|[./_-])(?:tests?|spec)\.[^/]+$|(?:^|\/)test_[^/]+\.py$/;
const decoder = new TextDecoder("utf-8", { fatal: true });

interface Parsed {
	text: string;
	scan?: ImportScan;
}

interface Input {
	stamp?: string;
	digest: string;
	/** Locks affect verification, but their bytes are never kept or exposed. */
	parsed?: Parsed;
}

interface Candidate {
	path: string;
	size: number;
	kind: "lock" | "manifest" | "source";
	input?: Input;
}

interface Snapshot {
	root: string;
	inputs: Map<string, Input>;
	graph: SourceGraph;
}

const snapshots = new WeakMap<ToolConversationState, Snapshot>();

function candidateKind(file: string): Candidate["kind"] | undefined {
	if (file.startsWith("/") || /[\\:\0\r\n]|(?:^|\/)\.{1,2}(?:\/|$)/.test(file) || SENSITIVE.test(file)) return;
	const name = path.posix.basename(file);
	if (EXCLUDED_LOCK_FILES.has(name)) return "lock";
	// Empty modules (notably Python package initializers) still resolve imports.
	if (!eligibleFile(file, 1, false)) return;
	if (MANIFEST.test(name)) return "manifest";
	if (SOURCE.test(name)) return "source";
}

async function readInput(
	root: string,
	file: Candidate,
	prior?: Input,
	signal?: AbortSignal,
): Promise<Input | undefined> {
	const absolute = path.join(root, file.path);
	const stat = await fs.lstat(absolute, { bigint: true });
	if (!stat.isFile() || stat.size !== BigInt(file.size)) return;
	const stamp = isStatOutsideRacyWindow(stat)
		? `${stat.dev}:${stat.ino}:${stat.size}:${stat.mtimeNs}:${stat.ctimeNs}`
		: undefined;
	if (stamp && prior?.stamp === stamp) return prior;

	// The native walk never follows links. Recheck containment and the opened
	// inode before reading in case a path was replaced since discovery.
	if (path.relative(root, await fs.realpath(absolute)) !== path.normalize(file.path)) return;
	const { O_RDONLY, O_NOFOLLOW, O_NONBLOCK } = fs.constants;
	const handle = await fs.open(absolute, O_RDONLY | (O_NOFOLLOW ?? 0) | (O_NONBLOCK ?? 0));
	let bytes: Buffer;
	try {
		const opened = await handle.stat({ bigint: true });
		if (!opened.isFile() || opened.dev !== stat.dev || opened.ino !== stat.ino || opened.size !== stat.size) return;
		throwIfAborted(signal);
		bytes = Buffer.allocUnsafe(file.size);
		let offset = 0;
		while (offset < file.size) {
			const { bytesRead } = await handle.read(bytes, offset, file.size - offset, offset);
			if (!bytesRead) return;
			offset += bytesRead;
		}
	} finally {
		await handle.close();
	}
	throwIfAborted(signal);
	const digest = new Bun.CryptoHasher("sha256").update(bytes).digest("hex");
	if (file.kind === "lock") return { digest, stamp };
	if (prior?.digest === digest) return { ...prior, stamp };
	if (bytes.includes(0)) return;
	const text = normalizeToLF(decoder.decode(bytes));
	const scan = file.kind === "source" ? await scanImports(file.path, text, signal) : undefined;
	return { digest, stamp, parsed: { text, scan } };
}

function link(
	parsed: Map<string, Parsed>,
	prior: Snapshot | undefined,
	gaps: string[],
	revision: string,
	revisionIncomplete: boolean,
	signal?: AbortSignal,
): SourceGraph {
	const files = new Map<string, SourceFile>();
	const consumers = new Map<string, string[]>();
	const resolver = new ImportResolver(parsed);
	if (resolver.invalidManifests) gaps.push(`${resolver.invalidManifests} unparseable package or compiler manifests`);
	let unresolved = 0;
	let remaining = MAX_SPECIFIERS;
	for (const [file, input] of parsed) {
		throwIfAborted(signal);
		const specifiers = input.scan?.specifiers;
		let source = prior?.inputs.get(file)?.parsed === input ? prior.graph.files.get(file) : undefined;
		if (specifiers?.length) {
			remaining -= specifiers.length;
			if (remaining < 0) source = undefined;
		}
		if (!source) {
			const modules = remaining >= 0 && specifiers?.length ? resolver.resolve(file, specifiers) : undefined;
			source = {
				path: file,
				text: input.text,
				test: !!input.scan && TEST.test(file),
				imports: modules?.size ? [...new Set(modules.values())] : [],
			};
			if (modules?.size) source.modules = modules;
		}
		files.set(file, source);
		if (specifiers && /\.[cm]?[jt]sx?$/.test(file)) {
			for (const spec of specifiers) {
				if (
					spec.startsWith(".") &&
					(!path.posix.extname(spec) || SOURCE.test(spec)) &&
					!source.modules?.has(spec)
				) {
					unresolved++;
				}
			}
		}
		for (const dependency of source.imports) {
			const list = consumers.get(dependency);
			if (list) list.push(file);
			else consumers.set(dependency, [file]);
		}
	}
	if (remaining < 0) gaps.push(IMPORT_LIMIT_GAP);
	if (unresolved) gaps.push(`${unresolved} unresolved relative script imports`);
	return { files, consumers, gaps, revision, revisionIncomplete };
}

/** Refresh the native listing each time. Only content edits require parsing;
 * additions, removals and manifest changes also invalidate resolution. */
export async function sourceGraph(session: ToolSession, signal?: AbortSignal): Promise<SourceGraph> {
	throwIfAborted(signal);
	if (getReadTextFileBridge(session)) {
		throw new ToolError("Workspace analysis cannot use disk snapshots when ACP manages file reads.");
	}
	const state = getToolConversationState(session);
	const root = await fs.realpath(session.cwd);
	const previous = snapshots.get(state);
	const prior = previous?.root === root ? previous : undefined;
	const listing = await listWorkspace({
		path: root,
		maxDepth: MAX_DEPTH,
		hidden: false,
		gitignore: true,
		reportDirectoryErrors: true,
		signal,
	});
	throwIfAborted(signal);
	const gaps: string[] = [];
	if (listing.truncated) gaps.push("Native workspace listing truncated");
	if (listing.unreadableDirectories.length)
		gaps.push(`${listing.unreadableDirectories.length} unreadable directories`);
	const candidates: Candidate[] = [];
	let bytes = 0;
	let oversized = 0;
	let depthLimited = false;
	for (const entry of listing.entries) {
		if (entry.fileType === FileType.Dir) {
			if (!depthLimited && entry.path.split("/").length === MAX_DEPTH) depthLimited = true;
			continue;
		}
		if (entry.fileType !== FileType.File) continue;
		const kind = candidateKind(entry.path);
		if (!kind) continue;
		if (entry.size === undefined || entry.size > (kind === "lock" ? MAX_LOCK_BYTES : MAX_FILE_BYTES)) {
			oversized++;
			continue;
		}
		if (candidates.length === MAX_FILES || bytes + entry.size > MAX_BYTES) {
			gaps.push(`Workspace limit reached at ${candidates.length} files (${bytes} bytes)`);
			break;
		}
		candidates.push({ path: entry.path, size: entry.size, kind });
		bytes += entry.size;
	}
	if (depthLimited) gaps.push(`Workspace depth limited to ${MAX_DEPTH}`);
	if (oversized) gaps.push(`${oversized} oversized or unstatable source or dependency files omitted`);

	let next = 0;
	let skipped = 0;
	async function worker(): Promise<void> {
		while (next < candidates.length) {
			throwIfAborted(signal);
			const file = candidates[next++]!;
			try {
				file.input = await readInput(root, file, prior?.inputs.get(file.path), signal);
			} catch {
				throwIfAborted(signal);
				// A disappearing, inaccessible or non-UTF8 file is not evidence.
			}
			if (!file.input) skipped++;
		}
	}
	await Promise.all(Array.from({ length: Math.min(candidates.length, READ_CONCURRENCY) }, worker));
	throwIfAborted(signal);
	if (skipped) gaps.push(`${skipped} unreadable, unsafe, binary or concurrently changed files omitted`);
	const revisionIncomplete = gaps.length > 0;

	// listWorkspace emits lexical path order, independent of read completion.
	const hash = new Bun.CryptoHasher("sha256");
	const inputs = new Map<string, Input>();
	const parsed = new Map<string, Parsed>();
	let incomplete = 0;
	let relink = !prior || prior.graph.gaps.includes(IMPORT_LIMIT_GAP);
	for (const { path: file, input } of candidates) {
		if (!input) continue;
		inputs.set(file, input);
		hash.update(file).update("\0").update(input.digest);
		if (!input.parsed) continue;
		parsed.set(file, input.parsed);
		if (input.parsed.scan?.incomplete) incomplete++;
		const old = prior?.inputs.get(file);
		if (!old || (!input.parsed.scan && old.digest !== input.digest)) relink = true;
	}
	if (incomplete) gaps.push(`Incomplete static import parsing in ${incomplete} files`);
	if (parsed.size !== prior?.graph.files.size) relink = true;
	const revision = hash.update(JSON.stringify(gaps)).digest("hex");
	const graph =
		prior?.graph.revision === revision
			? prior.graph
			: link(parsed, relink ? undefined : prior, gaps, revision, revisionIncomplete, signal);
	snapshots.set(state, { root, inputs, graph });
	return graph;
}

/** Multi-source BFS. Map iteration visits each newly appended consumer once. */
export function affected(graph: SourceGraph, roots: readonly string[], depth: number): Map<string, number> {
	const distances = new Map<string, number>();
	for (const root of roots) distances.set(root, 0);
	for (const [file, distance] of distances) {
		if (distance >= depth) break;
		for (const consumer of graph.consumers.get(file) ?? []) {
			if (!distances.has(consumer)) distances.set(consumer, distance + 1);
		}
	}
	return distances;
}
