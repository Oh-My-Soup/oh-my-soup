import type * as MnemopiNs from "@oh-my-soup/pi-mnemopi";
import type { Mnemopi } from "@oh-my-soup/pi-mnemopi";
import type { BeliefCandidate, BeliefLedger } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { type MnemopiEmbeddingProvider, withMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import { redactMemorySecrets } from "../memory-backend/redact";
import { judgeBeliefs } from "./belief-judge";
import type { SemanticInput } from "./observations";

const RECENT_LIMIT = 48;
const JUDGE_LIMIT = 6;

export type Encoder = Pick<
	typeof MnemopiNs,
	"embed" | "cosineSimilarity" | "currentEmbeddingModel" | "embeddingsDisabled" | "isApiModel"
>;

interface VectorCache {
	model: string;
	provider?: MnemopiEmbeddingProvider;
	apiUrl?: string;
	vectors: LRUCache<string, Float32Array>;
}

// Retain neither the bank nor the original assertions after their lifetimes.
const caches = new WeakMap<Mnemopi, VectorCache>();

function validVector(vector: Float32Array | null, dimension: number): vector is Float32Array {
	if (vector?.length !== dimension) return false;
	let nonzero = false;
	for (const value of vector) {
		if (!Number.isFinite(value)) return false;
		if (value !== 0) nonzero = true;
	}
	return nonzero;
}

/** Run inside the caller's runtime scope. Never retain plaintext as a cache key. */
export async function semanticVectors(
	memory: Mnemopi,
	texts: readonly string[],
	signal: AbortSignal,
	encoder: Encoder,
): Promise<Float32Array[] | undefined> {
	// The host installs its worker initializer before opening the bank. Use the
	// same scoped embed() path for local Slang/CPU and configured providers.
	const { currentEmbeddingModel, embed, embeddingsDisabled } = encoder;
	if (signal.aborted || embeddingsDisabled()) return;
	const model = currentEmbeddingModel();
	const { provider, apiUrl } = memory.runtimeOptions?.embeddings ?? {};
	let cache = caches.get(memory);
	if (!cache || cache.model !== model || cache.provider !== provider || cache.apiUrl !== apiUrl) {
		cache = { model, provider, apiUrl, vectors: new LRUCache({ max: 128 }) };
		caches.set(memory, cache);
	}
	const keys = texts.map(text => Bun.SHA256.hash(text, "hex"));
	const vectors = new Map<string, Float32Array>();
	const missing = new Map<string, string>();
	for (const [i, key] of keys.entries()) {
		const hit = cache.vectors.get(key);
		if (hit) vectors.set(key, hit);
		else missing.set(key, texts[i]);
	}
	if (missing.size) {
		const batch = await embed(Array.from(missing.values()));
		if (signal.aborted || batch?.length !== missing.size) return;
		// A provider may fail single rows (null); one failed row voids the batch.
		const dimension = batch[0]?.length ?? 0;
		if (!batch.every(vector => validVector(vector, dimension))) return;
		if (vectors.size && vectors.values().next().value?.length !== dimension) {
			cache.vectors.clear();
			return;
		}
		let index = 0;
		for (const key of missing.keys()) {
			const vector = batch[index++];
			cache.vectors.set(key, vector);
			vectors.set(key, vector);
		}
	}
	return keys.map(key => vectors.get(key)!);
}

function lexicalScores(texts: string[]): number[] {
	const words = /[\p{L}\p{N}]+/gu;
	const query = new Set(texts[0].toLowerCase().match(words));
	return texts.slice(1).map(text => {
		let matches = 0;
		for (const term of new Set(text.toLowerCase().match(words))) if (query.has(term)) matches++;
		return matches;
	});
}

function compatible(input: SemanticInput, candidate: BeliefCandidate): boolean {
	if (candidate.project !== input.project || candidate.sourceId === input.sourceId) return false;
	if (!!candidate.sessionOnly !== !!(input.sessionOnly || input.claim?.sessionOnly)) return false;
	if (candidate.sessionOnly && candidate.sessionId !== input.sessionId) return false;
	if (input.claim && input.claim.condition !== candidate.condition) return false;
	if (input.authority === "tool" && candidate.authority === "user") return false;
	if (candidate.evidence && input.claim?.evidence?.path !== candidate.evidence.path) return false;
	for (const field of [candidate.subject, candidate.predicate, candidate.value, candidate.condition]) {
		if (field && redactMemorySecrets(field) !== field) return false;
	}
	return true;
}

async function shortlist(
	memory: Mnemopi,
	input: SemanticInput,
	candidates: BeliefCandidate[],
	signal: AbortSignal,
	encoder: Encoder,
): Promise<BeliefCandidate[]> {
	if (!candidates.length) return candidates;
	const texts = [input.text];
	for (const { subject, predicate, value, condition } of candidates) {
		texts.push(`${subject} ${predicate.replaceAll("_", " ")} ${value}${condition ? ` (${condition})` : ""}`);
	}
	const vectors = await semanticVectors(memory, texts, signal, encoder);
	if (signal.aborted) return [];
	const scores = vectors
		? candidates.map((_, index) => encoder.cosineSimilarity(vectors[0], vectors[index + 1]))
		: lexicalScores(texts);
	// A stable tie retains source recency. Scores never reach the ledger.
	return candidates
		.map((candidate, index) => ({ candidate, score: scores[index] }))
		.sort((a, b) => b.score - a.score || b.candidate.observedAt - a.candidate.observedAt)
		.slice(0, JUDGE_LIMIT)
		.map(entry => entry.candidate);
}

export async function reconcileBeliefs(
	ledger: BeliefLedger,
	memory: Mnemopi,
	input: SemanticInput,
	signal: AbortSignal,
	encoder: Encoder,
): Promise<void> {
	const llm = memory.runtimeOptions?.llm;
	if (signal.aborted || llm?.enabled !== true || llm.allowRemote?.() === false) return;
	if (!llm.complete && !llm.baseUrl?.trim()) return;
	if (input.authority !== "user" && !(input.authority === "tool" && input.claim)) return;
	if (ledger.bank !== memory.bank || !input.text.trim() || !/^[a-f0-9]{64}$/.test(input.sourceHash)) return;
	if (redactMemorySecrets(input.text) !== input.text) return;
	await withMnemopiRuntimeOptions(memory.runtimeOptions, async () => {
		const { sourceId, sessionId, project, authority, sourceHash } = input;
		if (!ledger.isCurrentSource(sourceId, sourceHash)) return;
		const seen = new Set<string>();
		const recent = ledger.candidates(sessionId, project, sourceId, RECENT_LIMIT).filter(candidate => {
			if (!compatible(input, candidate)) return false;
			const key = JSON.stringify([candidate.slotKey, candidate.value]);
			if (seen.has(key)) return false;
			seen.add(key);
			return true;
		});
		// Structural claims already have their own deterministic observation.
		if (input.claim && !recent.length) return;
		const ranked = await shortlist(memory, input, recent, signal, encoder);
		if (signal.aborted || llm.allowRemote?.() === false || !ledger.isCurrentSource(sourceId, sourceHash)) return;
		const selected = ranked.filter(
			candidate => candidate.sourceHash && ledger.isCurrentSource(candidate.sourceId, candidate.sourceHash),
		);
		if (input.claim && !selected.length) return;
		const judgments = await judgeBeliefs(memory, input, selected, signal);
		if (signal.aborted || (input.claim && judgments.length !== 1)) return;
		for (const judgment of judgments) {
			const { relation, prior } = judgment;
			const claim = input.claim ?? judgment.claim;
			// A single assertion cannot vote in two slots, or resolve competing
			// values by the order in which the model happened to emit them.
			if (
				judgments.some(
					other =>
						other !== judgment &&
						other.claim.subject === claim.subject &&
						other.claim.predicate === claim.predicate &&
						other.claim.condition === claim.condition &&
						(other.claim.value === claim.value ||
							claim.cardinality !== "many" ||
							other.claim.cardinality !== "many"),
				)
			)
				continue;
			if (relation === "new") {
				if (input.claim || prior) continue;
			} else {
				if (!prior || !selected.includes(prior) || claim.condition !== prior.condition) continue;
				if (relation === "correction" && authority !== "user" && !input.claim?.correction) continue;
			}
			// The ledger verifies both source revisions atomically before binding
			// a match. Identity, evidence and scope never come from the classifier.
			ledger.observeSemantic(
				{
					...claim,
					sourceId,
					sessionId,
					project,
					authority,
					evidence: input.claim?.evidence,
					sessionOnly: input.sessionOnly || input.claim?.sessionOnly,
					correction: relation === "correction",
				},
				sourceHash,
				relation,
				prior,
			);
		}
	});
}
