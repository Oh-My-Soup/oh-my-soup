import * as path from "node:path";
import type { RecallResult } from "@oh-my-soup/pi-mnemopi";
import type {
	RewardArm,
	RewardEvidence,
	RewardLedger,
	RewardMode,
	RewardStats,
	RewardTarget,
} from "@oh-my-soup/pi-mnemopi/core/rewards";
import { isRecord, relativePathWithinNormalizedRoot, untilAborted, withLoopPhase } from "@oh-my-soup/pi-utils";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import { normalizeToLF, stripBom } from "../edit/normalize";
import type { FileChangeReport } from "../tools";
import { rewardCode } from "./reward-similarity";
import type { MnemopiScopedMemoryHit } from "./state";

const LIFETIME = 15 * 60_000;
const MAX_NUDGE = 0.03;

type Version = { id: string; key: string };
type Cue = { needle: string; pattern: string | RegExp };
type Delivery = Version & { cues: Cue[]; text: string; arm: RewardArm };
type Reuse = { memory: Delivery; exact: boolean };
type Similarity = (
	before: string,
	after: string,
	lessons: readonly string[],
	signal: AbortSignal,
) => Promise<number | undefined>;
type Finish = (passed: boolean) => void | Promise<void>;
type Observations = Map<RewardEvidence["kind"], { selection: string; passed: boolean }>;
type CheckedChange = { file: string; change: Change; source: string };
type Ranking = {
	versions: (Version | undefined)[];
	pair?: number;
	arm: RewardArm;
	expires: number;
};
type Failure = { kind: "failure"; source: string; selection: string; baseline: boolean };
type Change = {
	kind: "change";
	before: string;
	after: string;
	tool: string;
	agent?: string;
	checks?: Observations;
	previousChecks?: Observations;
	semantic?: Promise<Delivery | undefined>;
	failure?: Failure;
	/** Only cues absent at the start of this chain can have been introduced by it. */
	absent: WeakMap<Delivery, number>;
};
type FileState = Change | Failure | { kind: "blocked" } | { kind: "testing" };

export function rewardMemoryKey(bank: string, id: string, content: string): string {
	return Bun.SHA256.hash(JSON.stringify([bank, id, content]), "hex");
}

function language(file: string): string | undefined {
	// Only the graph's source languages. Verification independently requires a non-test indexed file.
	if (/(?:^|[./_-])(?:__tests__|tests?|specs?)(?:[./_-]|$)/i.test(file)) return;
	if (/\.[cm]?tsx?$/.test(file)) return "ts";
	if (/\.[cm]?jsx?$/.test(file)) return "js";
	if (/\.pyi?$/.test(file)) return "py";
	if (file.endsWith(".rs")) return "rs";
}

function discouraged(content: string, start: number): boolean {
	const prefix = content.slice(Math.max(0, start - 64), start);
	return /\b(?:avoid|never|not|don't|instead of|remove|replace)\b[^.;\n]*$/i.test(prefix);
}

function codeCues(content: string): Cue[] {
	const cues: Cue[] = [];
	// Only verbatim spans qualify for direct credit. A name alone needs evidence of invocation.
	const pattern = content.includes("`")
		? /(?<![\\`])`([^`\r\n]{12,192})`(?!`)/g
		: /(?<![\w$.'"])([a-zA-Z_$][\w$.]{9,189}\(\))(?![\w$'"])/g;
	for (const match of content.matchAll(pattern)) {
		const span = match[1]!;
		if (!/[a-zA-Z_$][\w$]*(?:[.([]|\s*(?:=>|=|::|->))|[a-z][A-Z]|[a-zA-Z]_[a-zA-Z]/.test(span)) continue;
		if (span.trim().length < 12 || /^\s*(?:\/\/|\/\*|#|["'])/.test(span)) continue;
		if (/^[\w$]+(?:(?:\.|::)[\w$]+)*$/.test(span.trim()) || discouraged(content, match.index)) continue;
		// Reformatting or changing arguments to a pre-existing call is not adoption.
		const name = /(?:^|\.|::)([a-zA-Z_$][\w$]*)\(/.exec(span)?.[1];
		cues.push({ needle: name ?? span, pattern: span });
		if (cues.length === 8) break;
	}

	// A distinctive API mentioned in prose or a signature can survive different arguments
	// and formatting. Preserve any receiver; never infer a call from an import or a declaration.
	const limit = cues.length + 8;
	const names = /(?<![\w$.:])([a-zA-Z_]\w*(?:(?:\.|::)[a-zA-Z_]\w*)*)(?![\w$])/g;
	for (const match of content.matchAll(names)) {
		const api = match[1]!;
		if (api.length < 12 || api.length > 96) continue;
		const name = /\w+$/.exec(api)![0];
		const qualified = name !== api;
		if (name.length < 10 || !/[a-z][A-Z]|[a-zA-Z]_[a-zA-Z]/.test(name)) continue;
		if (!qualified && !/[a-z](?:[A-Z]|_).*[a-z](?:[A-Z]|_)/.test(name)) continue;
		if (discouraged(content, match.index)) continue;
		const callee = api.replaceAll(".", "\\s*\\??\\.\\s*").replaceAll("::", "\\s*::\\s*");
		// Without a receiver, don't reinterpret an explicit zero-argument instruction.
		const empty = !qualified && /^\s*\(\s*\)/.test(content.slice(match.index + api.length));
		const args = empty ? "\\s*\\)(?!\\s*(?:\\{|:|=>))" : "(?![^()]*\\)\\s*(?:\\{|:|=>))";
		const start = "(?:^|[=;{}(,:.!&|?>]|\\b(?:return|await|new|yield)\\b)";
		const call = `${start}[ \\t]*${callee}\\s*(?:\\?\\.\\s*)?\\(${args}`;
		cues.push({ needle: name, pattern: new RegExp(call, "m") });
		if (cues.length === limit) break;
	}
	return cues;
}

/** Match whole identifiers in code, not substrings of longer names. */
function containsCode(source: string, code: string, pattern: string | RegExp): boolean {
	if (typeof pattern !== "string") return pattern.test(code);
	// Check the unmasked literal too: arguments may themselves contain strings.
	const start = source.indexOf(pattern);
	if (start < 0 || code[start] === " ") return false;
	if (/[\w$]/.test(pattern[0]!) && /[\w$]/.test(source.charAt(start - 1))) return false;
	return !/[\w$]/.test(pattern.at(-1)!) || !/[\w$]/.test(source.charAt(start + pattern.length));
}

/** Ephemeral owner of one local session's deliveries and mutation → verification chains. */
export class RewardSession {
	#closed = false;
	#ranked = new WeakMap<readonly RecallResult[], Ranking>();
	readonly #delivered = new LRUCache<string, Delivery>({ max: 64, ttl: LIFETIME });
	readonly #files = new LRUCache<string, FileState>({ max: 256, ttl: LIFETIME });
	readonly #controller = new AbortController();
	#comparing = 0;

	constructor(
		private readonly ledger: RewardLedger,
		readonly project: string,
		readonly sessionId: string,
		readonly mode: RewardMode,
		private readonly lookup: (id: string) => MnemopiScopedMemoryHit | null,
		private readonly bank: string,
		private readonly similarity?: Similarity,
	) {
		this.#closed = mode === "off" || !sessionId || !path.isAbsolute(project);
	}

	close(): void {
		this.#closed = true;
		this.#controller.abort();
		this.#files.clear();
		this.#delivered.clear();
		this.#ranked = new WeakMap();
	}

	stats(): RewardStats {
		return this.ledger.stats(this.mode);
	}

	forget(id: string, oldContent?: string): void {
		if (this.#closed) return;
		const delivery = this.#delivered.peek(id);
		this.#delivered.delete(id);
		try {
			const content = oldContent ?? this.lookup(id)?.row.content;
			const key = content === undefined ? delivery?.key : rewardMemoryKey(this.bank, id, content);
			if (key) this.ledger.forget(key);
		} catch {
			// A committed memory mutation must never be retried because of optional reward storage.
		}
	}

	/** The state lookup additionally gates stored scope and live belief decisions. */
	#version(id: string, result?: RecallResult): Version | undefined {
		try {
			const hit = this.lookup(id);
			if (!hit || hit.bank !== this.bank || hit.invalidated || hit.store !== "working") return;
			const { row } = hit;
			if (
				row.id !== id ||
				row.session_id !== this.bank ||
				row.veracity !== "tool" ||
				(row.source !== "coding-agent-learn" && row.source !== "coding-agent-retain") ||
				(result && (row.content !== result.content || row.source !== result.source))
			)
				return;
			const meta: unknown = typeof row.metadata === "string" ? JSON.parse(row.metadata) : row.metadata;
			if (
				!isRecord(meta) ||
				typeof meta.cwd !== "string" ||
				!path.isAbsolute(meta.cwd) ||
				path.relative(this.project, meta.cwd) !== "" ||
				meta.beliefGlobal ||
				meta.belief != null
			)
				return;
			return { id, key: rewardMemoryKey(this.bank, id, row.content) };
		} catch {
			return;
		}
	}

	#candidate(result: RecallResult): Version | undefined {
		if (
			result.truncated ||
			(result.source !== "coding-agent-learn" && result.source !== "coding-agent-retain") ||
			(result.tier !== undefined && result.tier !== "working") ||
			(result.tier_label !== undefined && result.tier_label !== "working") ||
			(result.scope !== undefined && result.scope !== "bank") ||
			(result.session_id !== undefined && result.session_id !== this.bank) ||
			(result.veracity !== undefined && result.veracity !== "tool") ||
			(result.trust_tier !== undefined && result.trust_tier !== "STATED") ||
			result.superseded_by
		)
			return;
		return this.#version(result.id, result);
	}

	/** Operates on the final filtered page only. Scores, cardinality and all other positions are immutable. */
	rank(results: RecallResult[]): void {
		if (this.#closed || !results.length) return;
		try {
			const versions = results.map(result => this.#candidate(result));
			const ranking: Ranking = { versions, arm: "shadow", expires: Date.now() + LIFETIME };
			this.#ranked.set(results, ranking);
			if (results.length < 2) return;
			const targets: RewardTarget[] = [];
			for (const version of versions) if (version) targets.push({ kind: "memory", key: version.key });
			if (targets.length < 2) return;
			const predictions = this.ledger.predict(targets);
			let next = 0;
			for (let i = 0; i + 1 < results.length; i++) {
				if (!versions[i]) continue;
				const first = predictions[next++]!;
				if (!versions[i + 1] || versions[i]!.id === versions[i + 1]!.id) continue;
				const left = results[i]!;
				const right = results[i + 1]!;
				if (left.score === undefined || right.score === undefined) continue;
				const gap = left.score - right.score;
				const advantage = 2 * MAX_NUDGE * (predictions[next]!.expected - first.expected);
				if (!(gap >= 0 && gap <= MAX_NUDGE && advantage > gap)) continue;
				ranking.arm = this.ledger.arm(this.mode, this.sessionId);
				ranking.pair = i;
				if (ranking.arm === "treatment") {
					results[i] = right;
					results[i + 1] = left;
					[versions[i], versions[i + 1]] = [versions[i + 1], versions[i]];
				}
				return;
			}
		} catch {
			this.#ranked.delete(results);
		}
	}

	deliver(results: readonly RecallResult[], shown?: readonly { id: string; cut?: boolean }[]): void {
		const ranking = this.#ranked.get(results);
		if (!ranking || this.#closed) return;
		this.#ranked.delete(results);
		if (Date.now() >= ranking.expires) return;
		try {
			const visible = results.map((result, index) => {
				const version = ranking.versions[index];
				if (!version || version.id !== result.id) return;
				if (shown && !shown.some(row => row.id === result.id && !row.cut)) return;
				return this.#candidate(result)?.key === version.key ? version : undefined;
			});
			const { pair, arm } = ranking;
			const proposed = pair !== undefined && !!visible[pair] && !!visible[pair + 1];
			if (proposed) this.ledger.exposure(arm);
			for (const [index, version] of visible.entries()) {
				if (!version) continue;
				const exposure = proposed && (index === pair || index === pair + 1) ? arm : "shadow";
				const previous = this.#delivered.peek(version.id);
				// A second intact recall must not detach the pre-edit receipt from a
				// pending verification. Changed content or trial assignment is new evidence.
				if (previous?.key === version.key && previous.arm === exposure) {
					this.#delivered.set(version.id, previous);
					continue;
				}
				const cues = codeCues(results[index]!.content);
				if (!cues.length && !this.similarity) continue;
				this.#delivered.set(version.id, {
					...version,
					text: results[index]!.content,
					cues,
					arm: exposure,
				});
			}
		} catch {
			// Delivery already happened. Never affect its result or trigger a retry.
		}
	}

	#sourcePath(absolute: string): string | undefined {
		if (this.#closed || !path.isAbsolute(absolute)) return;
		const file = relativePathWithinNormalizedRoot(this.project, absolute)?.replaceAll(path.sep, "/");
		return file && language(file) ? file : undefined;
	}

	recordChange(change: FileChangeReport): void {
		const file = this.#sourcePath(change.path);
		if (!file) return;
		const { agent, tool, after } = change;
		const original = normalizeToLF(stripBom(change.before ?? "").text);
		const updated = after === null ? null : normalizeToLF(stripBom(after).text);
		const before = Bun.SHA256.hash(original, "hex");
		const latest = updated === null ? "" : Bun.SHA256.hash(updated, "hex");
		if (agent && tool === "task") {
			this.#record(file, before, latest, tool, agent.agent);
			return;
		}
		this.#record(file, before, latest, agent ? "" : tool, undefined, original, updated);
	}

	/** Only live child mutation receipts and successful merge-backs qualify, never a child's answer. */
	recordDelegatedChange(file: string, beforeHash: string, afterHash: string, agent: string): void {
		const relative = this.#sourcePath(file);
		if (relative) this.#record(relative, beforeHash, afterHash, "task", agent);
	}

	#record(
		file: string,
		before: string,
		latest: string,
		tool: string,
		agent?: string,
		original?: string,
		updated?: string | null,
	): void {
		const prior = this.#files.peek(file);
		if (prior?.kind === "blocked") return;
		const delegated = tool === "task" && !!agent && /^[a-f0-9]{64}$/.test(before) && /^[a-f0-9]{64}$/.test(latest);
		if (!latest || (!delegated && tool !== "edit" && tool !== "write" && tool !== "ast_edit")) {
			this.#files.set(file, { kind: "blocked" });
			return;
		}
		if (before === latest) return;
		if (prior?.kind === "change") {
			if (prior.after !== before || prior.agent !== agent || (!prior.checks && prior.tool !== tool)) {
				this.#files.set(file, { kind: "blocked" });
				return;
			}
			if (prior.before === latest) {
				this.#files.delete(file);
				return;
			}
			if (!prior.checks) {
				// Replace rather than mutate: an in-flight check belongs to the old revision.
				this.#files.set(file, {
					...prior,
					after: latest,
					semantic: this.#compare(prior.absent, original, updated),
				});
				return;
			}
		}
		const absent = new WeakMap<Delivery, number>();
		if (original !== undefined) {
			for (const memory of this.#delivered.values()) {
				let mask = 0;
				for (const [index, cue] of memory.cues.entries()) if (!original.includes(cue.needle)) mask |= 1 << index;
				absent.set(memory, mask);
			}
		}
		this.#files.set(file, {
			kind: "change",
			before,
			after: latest,
			tool,
			agent,
			absent,
			semantic: this.#compare(absent, original, updated),
			failure: prior?.kind === "failure" && prior.source === before ? prior : undefined,
			previousChecks: prior?.kind === "change" ? prior.checks : undefined,
		});
	}

	/** Compare the actual delta while the edit is in hand. Never retain source snapshots. */
	#compare(
		absent: WeakMap<Delivery, number>,
		before?: string,
		after?: string | null,
	): Promise<Delivery | undefined> | undefined {
		if (!this.similarity || before === undefined || !after || this.#comparing >= 4) return;
		if (this.#reuse(absent, after) !== undefined) return;
		const candidates: Delivery[] = [];
		for (const memory of this.#delivered.values()) {
			// A later delivery cannot prove absence.
			if (!absent.has(memory)) return;
			candidates.push(memory);
			if (candidates.length > 16) return;
		}
		if (!candidates.length) return;
		const compare = this.similarity;
		const signal = AbortSignal.any([this.#controller.signal, AbortSignal.timeout(3000)]);
		this.#comparing++;
		return untilAborted(signal, () =>
			compare(
				before,
				after,
				candidates.map(item => item.text),
				signal,
			),
		)
			.then(index => (index === undefined ? undefined : candidates[index]))
			.catch(() => undefined)
			.finally(() => {
				this.#comparing--;
			});
	}

	/** Relative paths with live, unexpired write receipts, newest first. */
	*pendingFiles(languages?: readonly string[]): IterableIterator<string> {
		for (const file of this.#files.keys()) {
			if (this.#files.peek(file)?.kind !== "change") continue;
			if (!languages || languages.includes(language(file)!)) yield file;
		}
	}

	observeFailure(file: string, source: string, selection: string, baseline: boolean): void {
		if (this.#closed || !selection || !language(file)) return;
		const digest = Bun.SHA256.hash(source, "hex");
		const prior = this.#files.peek(file);
		if (prior?.kind === "change" && prior.after !== digest) return;
		this.#files.set(file, { kind: "failure", source: digest, selection, baseline });
	}

	/** null means conflicting or late evidence: do not fall back to a different lesson. */
	#reuse(absent: WeakMap<Delivery, number>, source: string): Reuse | null | undefined {
		let code: string | undefined;
		let match: Reuse | undefined;
		for (const memory of this.#delivered.values()) {
			const mask = absent.get(memory);
			for (const [index, cue] of memory.cues.entries()) {
				if (mask !== undefined && !(mask & (1 << index))) continue;
				if (!source.includes(cue.needle)) continue;
				code ??= rewardCode(source, true);
				if (code === undefined) return null;
				if (!containsCode(source, code, cue.pattern)) continue;
				if (match || mask === undefined) return null;
				match = { memory, exact: typeof cue.pattern === "string" };
				break;
			}
		}
		return match;
	}

	#match(entries: CheckedChange[]): Reuse | null | undefined {
		let match: Reuse | undefined;
		for (const { change, source } of entries) {
			if (change.agent) return null;
			const found = this.#reuse(change.absent, source);
			if (found === null) return null;
			if (!found) continue;
			if (match && match.memory !== found.memory) return null;
			if (!match || found.exact) match = found;
		}
		if (match && this.#version(match.memory.id)?.key !== match.memory.key) return null;
		return match;
	}

	/** Consume the edit before a strict verification; stale or abandoned runs cannot be replayed. */
	begin(file: string, source: string, revision: string, selection: string): Finish | undefined {
		if (this.#closed) return;
		const change = this.#files.peek(file);
		if (change?.kind === "change" && change.checks?.has("test")) return;
		this.#files.delete(file);
		if (change?.kind !== "change" || !revision || !selection || change.after !== Bun.SHA256.hash(source, "hex"))
			return;
		const flight: FileState = { kind: "testing" };
		this.#files.set(file, flight);
		return this.#predict(
			[{ file, change, source }],
			revision,
			selection,
			{ kind: "test", weight: 1, eligible: true },
			true,
			() => {
				if (this.#files.peek(file) !== flight) return false;
				this.#files.delete(file);
				return true;
			},
		);
	}

	/** One invocation is one observation. A diagnostic must not consume a pending test. */
	beginObservation(
		sources: ReadonlyMap<string, string>,
		selection: string,
		evidence: RewardEvidence,
	): Finish | undefined {
		if (this.#closed || !selection || !sources.size) return;
		const entries: CheckedChange[] = [];
		for (const [file, source] of sources) {
			const change = this.#files.peek(file);
			if (change?.kind !== "change" || change.after !== Bun.SHA256.hash(source, "hex")) return;
			if (!change.checks?.has(evidence.kind)) entries.push({ file, change, source });
		}
		if (!entries.length) return;
		entries.sort((a, b) => a.file.localeCompare(b.file));
		const revision = Bun.SHA256.hash(JSON.stringify(entries.map(({ file, change }) => [file, change.after])), "hex");
		// Already observed files cannot earn credit again or be dropped to manufacture uniqueness.
		const allFresh = entries.length === sources.size;
		return this.#predict(entries, revision, selection, evidence, allFresh, passed => {
			if (entries.some(({ file, change }) => this.#files.peek(file) !== change || change.checks?.has(evidence.kind)))
				return false;
			for (const { change } of entries) {
				change.checks ??= new Map();
				change.checks.set(evidence.kind, { passed, selection });
			}
			return true;
		});
	}

	#predict(
		entries: CheckedChange[],
		revision: string,
		selection: string,
		evidence: RewardEvidence,
		allFresh: boolean,
		claim: (passed: boolean) => boolean,
	): Finish | undefined {
		try {
			const targets = new Map<string, RewardTarget>();
			for (const { file, change } of entries) {
				const lang = language(file)!;
				const previous = change.previousChecks?.get(evidence.kind);
				let strategy = change.agent ? "delegated" : "direct";
				if (change.failure?.selection === selection)
					strategy = change.failure.baseline ? "baseline-first" : "repair";
				else if (previous?.selection === selection && !previous.passed) strategy = "repair";
				const toolKey = `${change.tool}:${lang}`;
				const strategyKey = `${strategy}:${lang}`;
				targets.set(toolKey, { kind: "tool", key: toolKey });
				targets.set(strategyKey, { kind: "strategy", key: strategyKey });
			}
			const reuse = allFresh ? this.#match(entries) : null;
			const semantic = reuse === undefined && entries.length === 1 ? entries[0]!.change.semantic : undefined;
			// Discount indirect API and batch associations below the trial threshold even on a strict test.
			const confidence = reuse ? (reuse.exact ? 1 : 0.6) * (entries.length === 1 ? 1 : 0.7) : 0.85;
			// Freeze every possible prediction before the check, never after seeing the result.
			const candidates = reuse ? [reuse.memory] : semantic ? [...this.#delivered.values()] : [];
			const predictions = withLoopPhase("mnemopi.recall", () =>
				this.ledger.predict([
					...targets.values(),
					...candidates.map(({ key }) => ({ kind: "memory" as const, key })),
				]),
			);
			const files = entries.length === 1 ? entries[0]!.file : entries.map(entry => entry.file);
			const attempt = Bun.SHA256.hash(JSON.stringify([files, revision, selection]), "hex");
			let finished = false;
			return passed => {
				if (finished || this.#closed) return;
				finished = true;
				const settle = (memory?: Delivery) => {
					if (this.#closed || !claim(passed)) return;
					try {
						const matched =
							memory &&
							this.#delivered.peek(memory.id) === memory &&
							this.#version(memory.id)?.key === memory.key
								? candidates.indexOf(memory)
								: -1;
						const selected = matched >= 0 ? predictions[targets.size + matched] : undefined;
						predictions.length = targets.size;
						if (selected) {
							selected.weight = confidence;
							predictions.push(selected);
						}
						const arm = selected && memory ? memory.arm : "shadow";
						withLoopPhase("mnemopi.retain", () =>
							this.ledger.settle(attempt, predictions, passed, arm, this.sessionId, Date.now(), evidence),
						);
					} catch {
						// Feedback storage cannot change the result of a check.
					}
				};
				if (semantic) return semantic.then(settle);
				settle(reuse?.memory);
			};
		} catch {
			return;
		}
	}
}
