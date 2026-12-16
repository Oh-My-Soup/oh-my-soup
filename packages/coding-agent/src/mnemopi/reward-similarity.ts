import type { Mnemopi } from "@oh-my-soup/pi-mnemopi";
import { withMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { redactMemorySecrets } from "../memory-backend/redact";
import { type Encoder, semanticVectors } from "./semantic";

const MAX_SOURCE = 128 * 1024;
const MAX_SNIPPET = 1024;
const MAX_LESSONS = 16;
const MAX_LESSON_CHARS = 8192;

// Quoted examples, docstrings and comments are not evidence that a lesson was applied.
// Consume literals alongside comments so comment markers in strings cannot hide later code.
const NON_CODE =
	/\/\*.*?(?:\*\/|$)|\/\/[^\n]*|#[^\n]*|("""|''').*?(?:\1|$)|`(?:[^`\\]|\\.)*(?:`|$)|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'/gs;

export function rewardCode(source: string, preserveOffsets = false): string | undefined {
	const code = preserveOffsets
		? source.replace(NON_CODE, match => " ".repeat(match.length))
		: source.replace(NON_CODE, " ");
	// A stray terminator can indicate a nested block comment we couldn't safely strip.
	return code.includes("*/") ? undefined : code;
}

function codeLines(source: string): Map<string, string> {
	const lines = new Map<string, string>();
	for (const line of source.split("\n")) {
		const key = line.replace(/\s+/g, "");
		if (/\p{L}/u.test(key)) lines.set(key, line.trim());
	}
	return lines;
}

/** Set difference, not a bounding hunk: moves and context between disjoint edits do not count. */
function difference(lines: Map<string, string>, other: Map<string, string>): string | undefined {
	let snippet = "";
	for (const [key, line] of lines) {
		if (other.has(key)) continue;
		if (snippet.length + line.length + (snippet ? 1 : 0) > MAX_SNIPPET) return;
		snippet += snippet ? `\n${line}` : line;
	}
	return snippet;
}

function changedSnippets(before: string, after: string): string[] | undefined {
	const oldCode = rewardCode(before);
	const newCode = rewardCode(after);
	if (oldCode === undefined || newCode === undefined) return;
	if (oldCode.replace(/\s+/g, "") === newCode.replace(/\s+/g, "")) return;
	const original = codeLines(oldCode);
	const updated = codeLines(newCode);
	const added = difference(updated, original);
	if (!added || added.length < 12 || redactMemorySecrets(added) !== added) return;
	const removed = difference(original, updated);
	if (removed === undefined || redactMemorySecrets(removed) !== removed) return;
	return removed ? [added, removed] : [added];
}

function selectLesson(vectors: Float32Array[], first: number, cosine: Encoder["cosineSimilarity"]): number | undefined {
	let winner = -1;
	let best = -Infinity;
	let runnerUp = -Infinity;
	for (let i = first; i < vectors.length; i++) {
		const score = cosine(vectors[0], vectors[i]);
		if (!Number.isFinite(score)) return;
		if (score > best) {
			runnerUp = best;
			best = score;
			winner = i;
		} else runnerUp = Math.max(runnerUp, score);
	}
	// Require a strong, unique match and an improvement over the code it replaced.
	if (best < 0.78 || best - runnerUp < 0.08) return;
	if (first === 2) {
		const prior = cosine(vectors[1], vectors[winner]);
		if (!Number.isFinite(prior) || best - prior < 0.1) return;
	}
	return winner - first;
}

/** Only an already-running local encoder may see a change. An unavailable model is not a negative vote. */
export function rewardSimilarity(
	memory: Mnemopi,
	encoder: Encoder,
): (before: string, after: string, lessons: readonly string[], signal: AbortSignal) => Promise<number | undefined> {
	const embeddings = memory.runtimeOptions?.embeddings;
	const scope = { embeddings: { ...embeddings, allowRemote: () => false, allowLocalLoad: () => false } };
	return async (before, after, lessons, signal) => {
		if (
			signal.aborted ||
			!lessons.length ||
			lessons.length > MAX_LESSONS ||
			before.length > MAX_SOURCE ||
			after.length > MAX_SOURCE ||
			before === after ||
			embeddings?.provider ||
			embeddings?.apiUrl ||
			embeddings?.disabled
		)
			return;
		try {
			return await withMnemopiRuntimeOptions(scope, async () => {
				if (
					embeddings?.allowLocal?.() === false ||
					encoder.embeddingsDisabled() ||
					encoder.isApiModel(encoder.currentEmbeddingModel())
				)
					return;
				const texts = changedSnippets(before, after);
				if (!texts) return;
				const first = texts.length;

				// Never discard alternatives to fit the budget: that could manufacture a winner.
				let total = 0;
				for (const lesson of lessons) {
					total += lesson.length;
					if (total > MAX_LESSON_CHARS || !lesson.trim() || redactMemorySecrets(lesson) !== lesson) return;
					texts.push(lesson);
				}
				const vectors = await semanticVectors(memory, texts, signal, encoder);
				if (!vectors || signal.aborted || embeddings?.allowLocal?.() === false) return;
				return selectLesson(vectors, first, encoder.cosineSimilarity);
			});
		} catch {
			return;
		}
	};
}
