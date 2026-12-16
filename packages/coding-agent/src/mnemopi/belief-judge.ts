import { type } from "@oh-my-soup/omstype";
import type { Mnemopi } from "@oh-my-soup/pi-mnemopi";
import type { BeliefCandidate, BeliefClaim } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { complete } from "@oh-my-soup/pi-mnemopi/core/local-llm";
import { withMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { prompt, untilAborted } from "@oh-my-soup/pi-utils";
import { redactMemorySecrets } from "../memory-backend/redact";
import judgeTemplate from "../prompts/memories/belief-judge.md" with { type: "text" };
import type { SemanticInput } from "./observations";

const TIMEOUT_MS = 15_000;
const MIN_CONFIDENCE = 0.9;
const field = (max: number) => type("string").atMostLength(max).matching(/\S/);
const verdict = type({
	"+": "reject",
	subject: field(256),
	predicate: field(128),
	value: field(1024),
	condition: field(512).or("null"),
	cardinality: "'state' | 'single' | 'many'",
	relation: "'new' | 'confirmation' | 'contradiction' | 'correction'",
	prior: "number | null",
	quote: field(2048),
	confidence: "0 <= number <= 1",
});

type Verdict = typeof verdict.infer;
interface Judgment {
	claim: BeliefClaim;
	relation: Verdict["relation"];
	prior?: BeliefCandidate;
}

// Only these public fact fields enter the prompt. Never serialize a candidate,
// structured claim, or the source envelope wholesale (paths, hashes, authority).
function fact({ subject, predicate, value, condition, cardinality }: BeliefClaim) {
	return { subject, predicate, value, condition: condition ?? null, cardinality };
}

function grounded(input: SemanticInput, row: Verdict): boolean {
	const { subject, predicate, value, condition, quote } = row;
	const fields = [subject, predicate, value];
	if (condition !== null) fields.push(condition);
	if (fields.some(s => s.trim() !== s || s.includes("[REDACTED]") || /[\p{Cc}\p{Cf}]/u.test(s))) return false;
	const typed = input.claim;
	if (typed) {
		return (
			subject === typed.subject &&
			predicate === typed.predicate &&
			value === typed.value &&
			condition === (typed.condition ?? null) &&
			(!typed.cardinality || typed.cardinality === row.cardinality) &&
			(quote === value || (input.text.includes(quote) && quote.includes(value)))
		);
	}
	return input.text.includes(quote) && fields.every(s => quote.includes(s));
}

function decode(raw: string, input: SemanticInput, candidates: readonly BeliefCandidate[]): Verdict[] {
	if (raw.length > 8192 || redactMemorySecrets(raw) !== raw) return [];
	const rows: unknown = JSON.parse(raw);
	if (!Array.isArray(rows) || rows.length > (input.claim ? 1 : 4)) return [];
	const results: Verdict[] = [];
	for (const row of rows) {
		if (!verdict.allows(row) || !grounded(input, row)) return [];
		const { subject, value, condition, cardinality, relation, confidence } = row;
		if (relation === "new") {
			if (row.prior !== null || confidence < MIN_CONFIDENCE) return [];
			results.push(row);
			continue;
		}
		if (row.prior === null || !Number.isInteger(row.prior)) return [];
		const prior = candidates[row.prior];
		if (!prior || (prior.condition ?? null) !== condition) return [];
		if (results.some(r => r.prior !== null && candidates[r.prior].slotKey === prior.slotKey)) return [];
		if (relation === "confirmation") {
			if (confidence < MIN_CONFIDENCE) return [];
		} else {
			if (prior.cardinality === "many" || cardinality === "many") return [];
			if (prior.value.toLowerCase() === value.toLowerCase()) return [];
			if (relation === "correction" && input.authority !== "user" && !input.claim?.correction) return [];
			if (confidence < MIN_CONFIDENCE && prior.subject !== subject) return [];
		}
		results.push(row);
	}
	return results;
}

function judgment(row: Verdict, input: SemanticInput, candidates: readonly BeliefCandidate[]): Judgment {
	const { subject, predicate, value, condition, cardinality, relation, prior } = row;
	const claim: BeliefClaim = { subject, predicate, value, cardinality };
	if (condition !== null) claim.condition = condition;
	if (input.sessionOnly || input.claim?.sessionOnly) claim.sessionOnly = true;
	if (input.claim?.evidence) claim.evidence = input.claim.evidence;
	if (relation === "correction") claim.correction = true;
	return prior === null ? { claim, relation } : { claim, relation, prior: candidates[prior] };
}

/** A review can settle a relation, never select a different claim or prior. */
function samePair(a: Verdict, b: Verdict): boolean {
	return (
		a.prior === b.prior &&
		a.subject === b.subject &&
		a.predicate === b.predicate &&
		a.value === b.value &&
		a.condition === b.condition &&
		a.cardinality === b.cardinality
	);
}

/** Best-effort classification, never a memory-extraction task (that replaces the prompt). */
export async function judgeBeliefs(
	memory: Mnemopi,
	input: SemanticInput,
	candidates: readonly BeliefCandidate[],
	signal: AbortSignal,
): Promise<Judgment[]> {
	const runtime = memory.runtimeOptions;
	const llm = runtime?.llm;
	if (signal.aborted || !llm?.enabled || (!llm.complete && !llm.baseUrl?.trim())) return [];
	if (!input.text.trim() || input.text.length > 4096) return [];
	if (input.authority !== "user" && !(input.authority === "tool" && input.claim)) return [];
	try {
		if (llm.allowRemote?.() === false) return [];
		const sessionOnly = !!(input.sessionOnly || input.claim?.sessionOnly);
		const scoped = candidates.filter(
			c =>
				c.sourceId !== input.sourceId &&
				c.project === input.project &&
				!(input.authority === "tool" && c.authority === "user") &&
				!!c.sessionOnly === sessionOnly &&
				(!sessionOnly || c.sessionId === input.sessionId) &&
				(!input.claim || c.condition === input.claim.condition),
		);
		if (scoped.length > 6) return [];
		const data = JSON.stringify({
			text: input.text,
			claim: input.claim ? fact(input.claim) : null,
			candidates: scoped.map(fact),
		});
		if (data.length > 12_288 || redactMemorySecrets(data) !== data) return [];
		const rendered = prompt.render(judgeTemplate, { input: data, review: null });
		const deadline = AbortSignal.any([signal, AbortSignal.timeout(TIMEOUT_MS)]);
		const maxTokens = Math.min(llm.maxTokens ?? 1024, 1024);
		const options = { temperature: 0, maxTokens, timeout: TIMEOUT_MS, signal: deadline };
		const raw = await untilAborted(deadline, async () => {
			if (llm.complete) return llm.complete(rendered, options);
			const allowRemote = () => !deadline.aborted && llm.allowRemote?.() !== false;
			return withMnemopiRuntimeOptions(
				{ ...runtime, llm: { ...llm, maxTokens, allowRemote, apiKey: llm.apiKey ?? "" } },
				() => complete(rendered, 0),
			);
		});
		if (!raw || deadline.aborted) return [];
		const rows = decode(raw, input, scoped);
		const uncertain = rows.filter(row => row.confidence < MIN_CONFIDENCE);
		if (uncertain.length) {
			const review = llm.review;
			if (!llm.complete || !review || llm.allowRemote?.() === false) return [];
			// Send only validated indexes alongside the original public projection.
			const request = prompt.render(judgeTemplate, {
				input: data,
				review: JSON.stringify(uncertain.map(row => row.prior)),
			});
			const answer = await untilAborted(deadline, async () => review(request, options));
			if (!answer || deadline.aborted) return [];
			const reviewed = decode(answer, input, scoped);
			if (reviewed.length !== uncertain.length) return [];
			for (const row of uncertain) {
				const match = reviewed.find(result => samePair(row, result));
				if (!match || match.confidence < MIN_CONFIDENCE) return [];
				row.relation = match.relation;
			}
		}
		return rows.map(row => judgment(row, input, scoped));
	} catch {
		// Provider failures, cancellation and malformed output must not affect retention.
		return [];
	}
}
