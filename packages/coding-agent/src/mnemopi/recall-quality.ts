import type * as MnemopiNs from "@oh-my-soup/pi-mnemopi";
import type { Mnemopi, RecallResult } from "@oh-my-soup/pi-mnemopi";
import { withMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { untilAborted } from "@oh-my-soup/pi-utils";
import { stripRetentionProtocolMarkers } from "../hindsight/content";
import { semanticVectors } from "./semantic";

const TRANSCRIPT = "coding-agent-transcript";
const SEMANTIC_LIMIT = 16;

/** Rehydrate only clipped transcripts on the bounded candidate page. The belief
 * filter needs complete user frames; never fetch raw text after projection. */
export function expandTranscripts(memory: Mnemopi, rows: RecallResult[]): void {
	for (const row of rows) {
		if (row.source !== TRANSCRIPT || !row.truncated || row.tier !== "working") continue;
		const raw = memory.beam.db
			.query<{ content: string }, [string]>("SELECT content FROM working_memory WHERE id = ?")
			.get(row.id);
		if (!raw) continue;
		row.content = raw.content;
		row.truncated = false;
	}
}

/** The offset refers to visible text, not the protocol markers. Resume uses the
 * original offset instead of sending a second query or persisting its contents. */
export function transcriptWindow(text: string, start: number, limit: number): string {
	if (text.length <= limit) return text;
	start = Math.min(start, text.length - limit + 2);
	if (start > 0 && /[\uDC00-\uDFFF]/.test(text[start])) start--;
	let end = start + limit - (start ? 2 : 1);
	if (/[\uD800-\uDBFF]/.test(text[end - 1])) end--;
	return `${start ? "…" : ""}${text.slice(start, end)}…`;
}

/** Reuse the active local bi-encoder on the visible passages (including facts,
 * which have no stored vectors). No second model load or remote passage upload. */
async function passageSimilarities(
	memory: Mnemopi,
	engine: typeof MnemopiNs,
	query: string,
	passages: string[],
): Promise<number[] | undefined> {
	const embeddings = memory.runtimeOptions?.embeddings;
	if (
		!passages.length ||
		embeddings?.disabled ||
		embeddings?.provider ||
		embeddings?.apiUrl ||
		embeddings?.allowLocal?.() === false
	)
		return;
	const local = { ...embeddings, allowRemote: () => false, allowLocalLoad: () => false };
	try {
		return await withMnemopiRuntimeOptions({ embeddings: local }, async () => {
			if (engine.embeddingsDisabled() || engine.isApiModel(engine.currentEmbeddingModel())) return;
			const vector = await engine.embedQuery(query);
			if (!vector) return;
			const signal = AbortSignal.timeout(1000);
			const documents = await untilAborted(signal, () => semanticVectors(memory, passages, signal, engine));
			if (!documents || local.allowLocal?.() === false || documents[0].length !== vector.length) return;
			return documents.map(document => engine.cosineSimilarity(vector, document));
		});
	} catch {
		// Local inference is optional; lexical evidence still has to clear the gate.
		return;
	}
}

export async function rankPassages(
	memory: Mnemopi,
	engine: typeof MnemopiNs,
	query: string,
	rows: RecallResult[],
	scorer: { terms: number; score(text: string): number },
): Promise<RecallResult[]> {
	if (!rows.length) return rows;
	const limit = engine.RECALL_CONTENT_PREVIEW_CHARS;
	// Preserve specific mixed-case identifiers. An unrelated project-wide
	// match is not evidence about a named product or code symbol.
	const names = query.match(/\b\w*[a-z][A-Z]\w*\b/g);
	const identifier = names && new RegExp(`\\b(?:${names.join("|")})\\b`, "i");
	const candidates = rows.map(row => {
		const transcript = row.source === TRANSCRIPT;
		let text = transcript ? stripRetentionProtocolMarkers(row.content) : row.content;
		let prefix: string | undefined;
		if (transcript && row.content.length > limit) {
			// Overlap by half a page so phrases spanning a boundary stay together.
			// Prefer the later window on a tie between repeated mentions.
			let best = 0;
			let start = 0;
			const last = Math.max(0, text.length - limit + 2);
			for (let offset = 0; ; offset = Math.min(last, offset + Math.floor(limit / 2))) {
				const score = scorer.score(text.slice(offset, offset + limit - 2));
				if (score > 0 && score >= best) {
					best = score;
					start = offset;
				}
				if (offset === last) break;
			}
			// The stored vector sees the beginning of a long episode. When
			// semantic and lexical evidence diverge, compare both passages.
			if (start && best < 0.5 && (row.dense_score ?? 0) >= 0.65) prefix = transcriptWindow(text, 0, limit);
			row.excerptStart = start;
			row.full_length = row.content.length;
			text = transcriptWindow(text, start, limit);
			row.truncated = true;
			row.content = text;
		}
		const durable = row.source === "coding-agent-learn" || row.source === "coding-agent-retain";
		const coverage = Math.max(
			scorer.score(text),
			row.tier === "fact" || row.projected ? (row.keyword_score ?? 0) : 0,
		);
		const priority = durable ? 0.24 : row.projected ? 0.15 : row.tier === "fact" ? 0.08 : transcript ? -0.08 : 0;
		const score = 0.5 * (row.score ?? 0) + 0.5 * coverage + priority;
		return { row, text, coverage, score, durable, prefix, prefixIndex: -1 };
	});
	candidates.sort((a, b) => b.score - a.score);
	const passages = candidates.slice(0, SEMANTIC_LIMIT).map(candidate => candidate.text);
	for (const candidate of candidates) {
		if (candidate.prefix && passages.length < SEMANTIC_LIMIT + 4) {
			candidate.prefixIndex = passages.push(candidate.prefix) - 1;
		}
	}
	const similarities = await passageSimilarities(memory, engine, query, passages);
	const results: RecallResult[] = [];
	for (const [i, candidate] of candidates.entries()) {
		const { row, durable, prefix, prefixIndex } = candidate;
		let { text, coverage, score } = candidate;
		let similarity = (i < SEMANTIC_LIMIT ? similarities?.[i] : undefined) ?? row.dense_score ?? 0;
		if (prefix && similarities && prefixIndex >= 0 && similarities[prefixIndex] > similarity) {
			similarity = similarities[prefixIndex];
			row.content = text = prefix;
			row.excerptStart = 0;
			const prefixCoverage = scorer.score(prefix);
			score += 0.5 * (prefixCoverage - coverage);
			coverage = prefixCoverage;
		}
		// Popularity, recency and a high relative FTS rank cannot establish relevance.
		// Explicit redirects and linked graph hits may have no query words left.
		const linked = row.redirected || row.voice_scores?.graph || row.voice_scores?.fact || row.voice_scores?.temporal;
		if (!linked) {
			if (identifier && !identifier.test(text)) continue;
			const threshold = scorer.terms <= 2 ? 0.35 : scorer.terms <= 5 ? 0.5 : 0.34;
			const lexical = coverage >= threshold || ((durable || row.projected) && coverage >= 0.25);
			const semantic = similarity >= (coverage > 0 ? 0.7 : 0.76);
			if (!lexical && !semantic) continue;
		}
		row.score = score + (similarity > 0 ? 0.5 * (similarity - 0.5) : 0);
		results.push(row);
	}
	return results.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
}
