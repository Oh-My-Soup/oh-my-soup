import type { Database } from "bun:sqlite";
import type { clipRecallContent, RecallResult } from "@oh-my-soup/pi-mnemopi";
import type { BeliefDecision, BeliefLedger, BeliefMode } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { withLoopPhase } from "@oh-my-soup/pi-utils";
import { evidenceDigest } from "./evidence";
import { turns } from "./observations";

type EvidenceAccess = Parameters<typeof evidenceDigest>[2] | null;
type Counters = { stale: number; suppressed: number; disputedHits: number };
type Provenance = { tier: "working" | "episodic" | "fact"; parent: string | null; source: string | null };
type Candidate = { result: RecallResult; sources: string[]; fact: boolean; transcript: boolean; direct: boolean };

const TRANSCRIPT = "coding-agent-transcript";

// Each Beam bank uses the bank name for both its session and its channel. The
// actual OMS session id is used separately for session-only ledger decisions.
const VISIBLE_MEMORY = `id = ?1 AND (session_id = ?2 OR channel_id = ?2 OR scope = 'global')
	AND superseded_by IS NULL AND (valid_until IS NULL OR valid_until > ?3)`;
const MAX_SUMMARY_SOURCES = 512;

/** Resolve even bare persisted ids. A fact may have been extracted from an
 * episode, not just from a working row. Never trust a cached summary's links. */
function resolveCandidates(db: Database, bank: string, results: readonly RecallResult[]): Candidate[] {
	const now = new Date().toISOString();
	const globalFacts = db.query("SELECT 1 FROM pragma_table_info('facts') WHERE name = 'scope' LIMIT 1").get();
	using lookup = db.prepare<Provenance, [string, string, string]>(`
		SELECT 'working' AS tier, NULL AS parent, source FROM working_memory WHERE ${VISIBLE_MEMORY}
		UNION ALL SELECT 'episodic', summary_of, source FROM episodic_memory WHERE ${VISIBLE_MEMORY}
		UNION ALL SELECT 'fact', source_msg_id, NULL FROM facts
			WHERE fact_id = ?1 AND (session_id = ?2 ${globalFacts ? "OR scope = 'global'" : ""})
		LIMIT 1`);
	const links = new Map<string, Provenance | null>();
	function visible(id: string): Provenance | null {
		const cached = links.get(id);
		if (cached !== undefined) return cached;
		const row = lookup.get(id, bank, now);
		links.set(id, row);
		return row;
	}
	const candidates: Candidate[] = [];
	for (const result of results) {
		let id = result.id;
		let row = visible(id);
		const fact = row?.tier === "fact";
		if (row?.tier === "fact" && row.parent) {
			id = row.parent;
			row = visible(id);
			if (row?.tier === "fact") continue;
		}
		if (!row) continue;
		if (row.tier === "episodic" && row.parent) {
			const sources = row.parent.split(",", MAX_SUMMARY_SOURCES + 1).map(part => part.trim());
			// Never make a decision on just the visible prefix of a summary.
			if (sources.length > MAX_SUMMARY_SOURCES || sources.some(source => visible(source)?.tier !== "working"))
				continue;
			const transcript = sources.some(source => visible(source)?.source === TRANSCRIPT);
			candidates.push({ result, sources, fact, transcript, direct: false });
		} else {
			candidates.push({ result, sources: [id], fact, transcript: row.source === TRANSCRIPT, direct: true });
		}
	}
	return candidates;
}

function collectDecisions(
	ledger: BeliefLedger,
	db: Database,
	results: readonly RecallResult[],
	session: string,
	project: string,
) {
	const resolved = resolveCandidates(db, ledger.bank, results);
	const ids = new Set(resolved.flatMap(candidate => candidate.sources));
	const decisions = ledger.decisions([...ids], session, project);
	// An in-place edit retains its working id. Its previously extracted facts
	// and summaries still carry the old text, even after the edit is observed.
	const candidates = resolved.filter(({ result, sources }) =>
		sources.every(id => id === result.id || !ledger.isRetiredSource(id)),
	);
	const replacements = new Map<string, RecallResult>();
	using replacement = db.prepare<RecallResult, [string, string, string]>(`
		SELECT id, content, source, timestamp, importance, 'working' AS tier, 'working' AS tier_label
		FROM working_memory WHERE ${VISIBLE_MEMORY}`);
	const now = new Date().toISOString();
	for (const claims of decisions.values()) {
		for (const claim of claims) {
			const id = claim.supersededBy;
			if (!id || replacements.has(id) || claim.status !== "superseded") continue;
			const row = replacement.get(id, ledger.bank, now);
			if (row) replacements.set(id, row);
		}
	}
	const missing = [...replacements.keys()].filter(id => !ids.has(id));
	if (missing.length) {
		for (const [id, claims] of ledger.decisions(missing, session, project)) decisions.set(id, claims);
	}
	return { candidates, decisions, replacements };
}

async function staleClaims(decisions: Map<string, BeliefDecision[]>, project: string, access: EvidenceAccess) {
	const stale = new Set<BeliefDecision>();
	const digests = new Map<string, string | undefined>();
	for (const claims of decisions.values()) {
		for (const claim of claims) {
			if (!claim.evidence || (claim.status !== "active" && claim.status !== "disputed")) continue;
			const { path, digest } = claim.evidence;
			// A recorded project or path is never authorization to read that location.
			if (!project || claim.project !== project || access === null) {
				stale.add(claim);
				continue;
			}
			if (!digests.has(path)) digests.set(path, await evidenceDigest(project, path, access));
			if (digests.get(path) !== digest) stale.add(claim);
		}
	}
	return stale;
}

function displayClaim(claim: BeliefDecision): string {
	const disputed = claim.status === "disputed" ? "[Disputed] " : "";
	const condition = claim.condition ? ` (${claim.condition})` : "";
	const session = claim.sessionOnly ? " (this session)" : "";
	return `${disputed}${claim.subject} ${claim.predicate}: ${claim.value}${condition}${session}`;
}

function transcriptCount(result: RecallResult): number | undefined {
	try {
		const metadata = typeof result.metadata_json === "string" ? JSON.parse(result.metadata_json) : result.metadata;
		return typeof metadata?.message_count === "number" ? metadata.message_count : undefined;
	} catch {
		// Malformed provenance cannot authorize showing additional user turns.
		return 0;
	}
}

type Projection = { row: RecallResult; claims: BeliefDecision[]; verbatim: boolean };

function renderProjection(
	id: string,
	{ row, claims, verbatim }: Projection,
	clip: typeof clipRecallContent,
): RecallResult {
	// The scoped caller windows unmodified transcript text after projection.
	if (verbatim && !claims.length && row.source === TRANSCRIPT) return row;
	if (verbatim) {
		const preview = row.truncated ? undefined : clip(row.content);
		const text = preview?.content ?? row.content;
		// A qualifier must survive clipping, not just appear somewhere in the full row.
		const qualified = claims.every(
			({ condition }) =>
				!condition || new RegExp(`(?<![\\w-])${RegExp.escape(condition)}(?![\\w-])`, "i").test(text),
		);
		if (qualified) {
			if (!preview?.truncated) return row;
			return { ...row, content: text, truncated: true, full_length: preview.fullLength };
		}
	}
	const preview = clip(claims.map(displayClaim).join("; "));
	// Do not copy the old metadata, fact fields or embed_text into a rewritten result.
	const { source, timestamp, score, tier, tier_label } = row;
	const origin = id === row.id ? { id, source, timestamp, score, tier, tier_label } : { id, score, tier: "working" };
	return {
		...origin,
		...(row.id === id && row.tier === "working" && source !== TRANSCRIPT ? { keyword_score: row.keyword_score } : {}),
		projected: true,
		...(row.redirected ? { redirected: true } : {}),
		content: preview.content,
		truncated: preview.truncated,
		full_length: preview.fullLength,
	};
}

/** Project only onto retrieved provenance and its current direct replacements.
 * Never splice text out of prose: a summary, fact or mixed memory containing a
 * retired claim is unsafe as a whole. Rebuild from the surviving claims instead. */
export async function projectBeliefs(
	ledger: BeliefLedger,
	db: Database,
	results: readonly RecallResult[],
	sessionId: string,
	project: string,
	mode: BeliefMode,
	counters: Counters,
	access: EvidenceAccess,
	clip: typeof clipRecallContent,
	matchPrior?: (text: string) => number,
): Promise<RecallResult[]> {
	if (mode === "off" || !results.length) return results.slice();
	const { candidates, decisions, replacements } = withLoopPhase("mnemopi.recall", () =>
		collectDecisions(ledger, db, results, sessionId, project),
	);
	const stale = await staleClaims(decisions, project, access);
	counters.stale += stale.size;
	counters.suppressed += results.length - candidates.length;
	const seen = new Set<string>();
	const projected = new Map<string, Projection>();

	function include(row: RecallResult, claims: BeliefDecision[], verbatim: boolean, id = row.id): boolean {
		const fresh = claims.filter(claim => {
			const key = JSON.stringify([claim.slotKey, claim.value]);
			if (seen.has(key)) return false;
			seen.add(key);
			return true;
		});
		if (!fresh.length) return false;
		const existing = projected.get(id);
		if (existing) {
			existing.claims.push(...fresh);
			existing.verbatim = false;
		} else {
			// Only user turns were observed. Assistant replies and earlier lines
			// in the same transcript are not evidence for the surviving claim.
			const safe =
				verbatim &&
				claims.length === fresh.length &&
				row.source !== TRANSCRIPT &&
				!/^\[role: /m.test(row.content) &&
				!fresh.some(claim => claim.status === "disputed" || claim.sessionOnly);
			projected.set(id, { row, claims: fresh, verbatim: safe });
		}
		return true;
	}

	// Best matching provenance wins a confirmation tie. Replacements inherit
	// the old search score, not the unrelated score of a second lexical match.
	candidates.sort((a, b) => (b.result.score ?? 0) - (a.result.score ?? 0));
	for (const { result, sources, fact, transcript, direct } of candidates) {
		let claims = sources.flatMap(id => decisions.get(id) ?? []);
		if (!claims.length) {
			projected.set(result.id, { row: result, claims, verbatim: true });
			continue;
		}
		const unrestricted =
			direct &&
			claims.every(
				claim => claim.status === "active" && !claim.sessionOnly && !claim.condition && !stale.has(claim),
			);
		// A precisely matched fact can survive an unrelated correction to its
		// source. Otherwise the entire provenance must be considered together.
		if (fact && !result.truncated) {
			const matches = claims.filter(claim => claim.value === result.content);
			if (matches.length) claims = matches;
			else if (
				unrestricted &&
				claims.every(
					claim => !claim.correction || !result.content.toLowerCase().includes(claim.subject.toLowerCase()),
				)
			) {
				// A sibling observation must not take over an independently
				// extracted fact's id, score or content.
				projected.set(result.id, { row: result, claims: [], verbatim: true });
				continue;
			}
		}
		const surviving = claims.filter(
			claim => (claim.status === "active" || claim.status === "disputed") && !stale.has(claim),
		);
		if (surviving.some(claim => claim.status === "disputed")) counters.disputedHits++;
		if (surviving.length === claims.length) {
			// Legacy transcripts can hold several unrelated turns. Keep their
			// user-only view, never unverified assistant text or retired claims.
			if (unrestricted && transcript && !fact && !result.truncated && !claims.some(claim => claim.correction)) {
				const users = Array.from(turns(result.content, true, transcriptCount(result)));
				if (users.length > 1) {
					const { id, source, timestamp, score, tier } = result;
					const row = { id, source, timestamp, score, tier, content: users.join("\n\n"), excerptStart: 0 };
					projected.set(id, { row, claims: [], verbatim: true });
					continue;
				}
			}
			// A higher-scoring retired hit may already have projected this very
			// source. Only a confirmation lost to a different id is suppressed.
			if (!include(result, surviving, !transcript) && !projected.has(result.id)) counters.suppressed++;
			continue;
		}
		counters.suppressed++;
		for (const claim of claims) {
			if (claim.status !== "superseded" || !claim.supersededBy) continue;
			// A mixed source can match for a completely different reason. Only
			// a match on the retired claim itself can transfer its relevance.
			if (matchPrior && !matchPrior(displayClaim(claim))) continue;
			const replacement = replacements.get(claim.supersededBy);
			if (!replacement) continue;
			const current = decisions.get(replacement.id) ?? [];
			const winners = current.filter(
				other => other.slotKey === claim.slotKey && other.status === "active" && !stale.has(other),
			);
			if (winners.length) {
				include(
					{ ...replacement, score: result.score, redirected: true },
					winners,
					winners.length === current.length,
				);
			}
		}
		// A rewritten derivative must point to the surviving source, not to
		// the obsolete fact or to a summary containing rejected siblings.
		if (surviving.length) {
			for (const [id, group] of Map.groupBy(surviving, claim => claim.sourceId)) include(result, group, false, id);
		}
	}
	if (mode === "shadow") return results.slice();
	return Array.from(projected, ([id, projection]) => renderProjection(id, projection, clip));
}
