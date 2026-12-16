import * as path from "node:path";
import type { RewardEvidence } from "@oh-my-soup/pi-mnemopi/core/rewards";
import { isRecord, relativePathWithinNormalizedRoot } from "@oh-my-soup/pi-utils";
import { normalizeToLF, stripBom } from "../edit/normalize";
import type { ToolSession } from "../tools";
import { ImportResolver, scanImports } from "../tools/insight/imports";
import { readEvidenceText } from "./evidence";
import { localRewards } from "./reward-owner";

export interface RewardCheck {
	kind: RewardEvidence["kind"];
	cwd: string;
	selection: string;
	paths?: readonly string[];
	tests?: readonly string[];
	packages?: readonly string[];
	languages?: readonly string[];
}

type FinishCheck = (passed: boolean) => Promise<void>;
const MAX_FILES = 32;
const WEIGHTS: Record<RewardCheck["kind"], number> = { test: 0.45, build: 0.3, typecheck: 0.4, diagnostics: 0.2 };

function relative(root: string, absolute: string): string | undefined {
	return relativePathWithinNormalizedRoot(root, absolute)?.replaceAll(path.sep, "/");
}

function checkKey(kind: RewardCheck["kind"], cwd: string, selection: string): string {
	return Bun.SHA256.hash(JSON.stringify([kind, cwd, selection]), "hex");
}

/** Read only the captured project inputs, never a workspace scan for a routine command. */
async function snapshot(session: ToolSession, file: string): Promise<string | undefined> {
	const text = await readEvidenceText(session.cwd, file, session);
	return text === undefined ? undefined : normalizeToLF(stripBom(text).text);
}

/** A package switch is not a workspace-wide result. Resolve it against the edited crate's manifest. */
async function inCrate(
	session: ToolSession,
	file: string,
	names: readonly string[],
	manifests: Map<string, string>,
): Promise<boolean> {
	if (!file.endsWith(".rs")) return false;
	let dir = path.posix.dirname(file);
	for (;;) {
		const manifest = path.posix.join(dir, "Cargo.toml");
		let name = manifests.get(manifest);
		if (name === undefined) {
			const source = await readEvidenceText(session.cwd, manifest, session);
			const parsed = source && Bun.TOML.parse(source);
			const pkg = isRecord(parsed) ? parsed.package : undefined;
			name = isRecord(pkg) && typeof pkg.name === "string" ? pkg.name : "";
			manifests.set(manifest, name);
		}
		if (name) return names.includes(name);
		if (dir === ".") return false;
		dir = path.posix.dirname(dir);
	}
}

/** Resolve named tests against recent edits, never the entire workspace. */
async function focusedSources(
	session: ToolSession,
	files: string[],
	tests: readonly string[],
	snapshots: Map<string, string>,
	signal?: AbortSignal,
) {
	const inputs = new Map(files.map(file => [file, { text: "" }]));
	const resolver = new ImportResolver(inputs);
	const probed = new Set<string>();
	async function probe(file: string) {
		if (probed.has(file)) return snapshots.get(file);
		if (signal?.aborted || probed.size >= MAX_FILES) return;
		probed.add(file);
		const text = await snapshot(session, file);
		if (text !== undefined) snapshots.set(file, text);
		return text;
	}

	// A test can import the package's public surface or an unchanged caller.
	// Use the same resolver as impact, but only one hop and never for trial evidence.
	let packages: ImportResolver | undefined;
	async function indirect(test: string, specifiers: readonly string[]): Promise<Set<string>> {
		const targets = new Set<string>();
		if (!/\.[cm]?[jt]sx?$/.test(test)) return targets;
		if (specifiers.some(spec => !spec.startsWith(".") && !spec.includes(":"))) {
			if (!packages) {
				const workspace = new Map(inputs);
				for (const file of files) {
					let dir = path.posix.dirname(file);
					for (;;) {
						const manifest = path.posix.join(dir, "package.json");
						const text = await probe(manifest);
						if (text !== undefined) {
							workspace.set(manifest, { text });
							break;
						}
						if (dir === ".") break;
						dir = path.posix.dirname(dir);
					}
				}
				packages = new ImportResolver(workspace);
			}
			for (const file of packages.resolve(test, specifiers).values()) if (inputs.has(file)) targets.add(file);
		}
		for (const spec of specifiers) {
			if (targets.size === files.length || signal?.aborted) break;
			if (!/^\.\.?\//.test(spec)) continue;
			const base = path.posix.join(path.posix.dirname(test), spec);
			if (base.startsWith("../")) continue;
			for (const file of ImportResolver.scriptCandidates(base)) {
				if (!/\.[cm]?[jt]sx?$/.test(file)) continue;
				if (probed.size >= MAX_FILES && !probed.has(file)) return new Set<string>();
				const source = await probe(file);
				if (source === undefined) continue;
				const scan = await scanImports(file, source, signal);
				if (!scan.incomplete) {
					for (const target of resolver.resolve(file, scan.specifiers).values()) targets.add(target);
				}
				break;
			}
		}
		return targets;
	}

	const matches = new Set<string>();
	let direct = true;
	for (const test of tests) {
		const source = await snapshot(session, test);
		if (source === undefined || signal?.aborted) return;
		snapshots.set(test, source);
		const scan = await scanImports(test, source, signal);
		const imports = resolver.resolve(test, scan.specifiers);
		if (scan.incomplete || !imports.size) direct = false;
		if (imports.size) {
			for (const file of imports.values()) matches.add(file);
		} else {
			if (!scan.incomplete) {
				const targets = await indirect(test, scan.specifiers);
				if (targets.size) {
					for (const file of targets) matches.add(file);
					continue;
				}
			}
			const name = path.posix
				.parse(test)
				.name.replace(/^test_/, "")
				.replace(/[._-](?:test|spec)$/, "");
			const byName = files.filter(file => path.posix.parse(file).name === name);
			if (byName.length !== 1) return;
			matches.add(byName[0]!);
		}
	}
	return { matches, direct };
}

/** Capture the owner, file versions and predictions before execution. A missed observation is not an error. */
export async function beginRewardCheck(
	session: ToolSession,
	check: RewardCheck,
	signal?: AbortSignal,
): Promise<FinishCheck | undefined> {
	try {
		const { cwd } = session;
		const id = session.getSessionId?.();
		if (!id || signal?.aborted || !check.selection || !path.isAbsolute(check.cwd)) return;
		const rewards = localRewards(session, id, cwd);
		if (!rewards) return;
		const dir = relative(cwd, check.cwd);
		if (dir === undefined) return;
		const candidates: string[] = [];
		const explicit = check.paths?.map(file => relative(cwd, path.resolve(check.cwd, file)));
		if (explicit?.includes(undefined)) return;
		const manifests = new Map<string, string>();
		for (const file of rewards.pendingFiles(check.languages)) {
			if (dir && !file.startsWith(`${dir}/`)) continue;
			if (explicit && !explicit.some(target => target === file || (target && file.startsWith(`${target}/`))))
				continue;
			if (check.packages && !(await inCrate(session, file, check.packages, manifests))) continue;
			candidates.push(file);
			if (candidates.length > MAX_FILES) return;
		}
		if (!candidates.length || signal?.aborted) return;
		const snapshots = new Map<string, string>();
		let files = candidates;
		let weight = WEIGHTS[check.kind];
		let eligible = false;
		if (check.tests?.length) {
			if (check.tests.length > MAX_FILES) return;
			const tests: string[] = [];
			for (const name of check.tests) {
				const test = relative(cwd, path.resolve(check.cwd, name));
				if (!test) return;
				tests.push(test);
			}
			const focused = await focusedSources(session, files, tests, snapshots, signal);
			if (!focused?.matches.size) return;
			files = [...focused.matches];
			eligible = focused.direct && files.length === 1 && tests.length === 1;
			weight = eligible ? 0.9 : focused.direct ? 0.65 : 0.5;
		}
		const sources = new Map<string, string>();
		for (const file of files) {
			const source = await snapshot(session, file);
			if (source === undefined || signal?.aborted) return;
			snapshots.set(file, source);
			sources.set(file, source);
		}
		if (localRewards(session, id, cwd) !== rewards) return;
		const finish = rewards.beginObservation(sources, checkKey(check.kind, dir, check.selection), {
			kind: check.kind,
			weight: weight / Math.sqrt(files.length),
			eligible,
		});
		if (!finish) return;
		return async passed => {
			try {
				for (const [file, before] of snapshots) {
					if (
						signal?.aborted ||
						localRewards(session, id, cwd) !== rewards ||
						(await snapshot(session, file)) !== before
					)
						return;
				}
				if (!signal?.aborted && localRewards(session, id, cwd) === rewards) await finish(passed);
			} catch {
				// Never turn a check into a failure because its feedback became unavailable.
			}
		};
	} catch {
		return;
	}
}

/** The write pipeline supplies already version-checked diagnostics for the exact committed bytes. */
export function recordDiagnosticResult(
	session: ToolSession,
	absolute: string,
	content: string,
	errored: boolean,
	signal?: AbortSignal,
): void {
	try {
		const id = session.getSessionId?.();
		const { cwd } = session;
		const file = relative(cwd, absolute);
		if (!id || !file || signal?.aborted) return;
		const rewards = localRewards(session, id, cwd);
		if (!rewards) return;
		const source = normalizeToLF(stripBom(content).text);
		const finish = rewards.beginObservation(new Map([[file, source]]), checkKey("diagnostics", "", "lsp"), {
			kind: "diagnostics",
			weight: WEIGHTS.diagnostics,
			eligible: false,
		});
		if (!finish) return;
		void snapshot(session, file)
			.then(current => {
				if (current === source && !signal?.aborted && localRewards(session, id, cwd) === rewards) {
					return finish(!errored);
				}
			})
			.catch(() => {});
	} catch {
		// The write and the diagnostic remain authoritative.
	}
}
