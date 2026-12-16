import { afterEach, describe, expect, it } from "bun:test";
import { Mnemopi, type MnemopiOptions } from "@oh-my-soup/pi-mnemopi";
import type { BeliefCandidate } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import type { MnemopiLlmCompleteOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { judgeBeliefs } from "../src/mnemopi/belief-judge";
import type { SemanticInput } from "../src/mnemopi/observations";

const source: SemanticInput = {
	text: "Orion now broadcasts on violet instead of amber.",
	sourceId: "new-source-id",
	sourceHash: "a".repeat(64),
	project: "private-project",
	sessionId: "private-session",
	authority: "user",
};
const candidate: BeliefCandidate = {
	subject: "Orion",
	predicate: "carrier",
	value: "amber",
	cardinality: "state",
	sourceId: "old-source-id",
	project: source.project,
	sessionId: source.sessionId,
	authority: "user",
	slotKey: "private-slot",
	observedAt: 100,
	evidence: { path: "private-file", digest: "b".repeat(64) },
};
const verdict = {
	subject: "Orion",
	predicate: "broadcasts on",
	value: "violet",
	condition: null,
	cardinality: "state",
	relation: "correction",
	prior: 0,
	quote: source.text,
	confidence: 0.99,
};
const uncertain = { ...verdict, relation: "contradiction", confidence: 0.72 };
const signal = new AbortController().signal;
const memories: Mnemopi[] = [];
function open(llm: MnemopiOptions["llm"]) {
	const memory = new Mnemopi({ dbPath: ":memory:", embeddings: false, reconcile: false, llm });
	memories.push(memory);
	return memory;
}
afterEach(() => {
	for (const memory of memories.splice(0)) memory.close();
});

describe("Mnemopi belief judge", () => {
	it("sends one comparison, not an extraction task, with only eligible public fields", async () => {
		const calls: { text: string; options?: MnemopiLlmCompleteOptions }[] = [];
		const memory = open((text, options) => {
			calls.push({ text, options });
			return JSON.stringify([verdict]);
		});
		const result = await judgeBeliefs(
			memory,
			source,
			[
				{ ...candidate, project: "elsewhere", value: "hidden-project" },
				{ ...candidate, sessionOnly: true, value: "hidden-session" },
				{ ...candidate, sourceId: source.sourceId, value: "self" },
				candidate,
			],
			signal,
		);
		expect(calls).toHaveLength(1);
		expect(calls[0].options?.task).toBeUndefined();
		expect(calls[0].options).toMatchObject({ temperature: 0, maxTokens: 1024, timeout: 15_000 });
		expect(calls[0].text).toContain(source.text);
		expect(calls[0].text).toContain('"predicate":"carrier"');
		expect(calls[0].text).not.toMatch(/private-|hidden-|source-id|self|a{64}|b{64}/);
		expect(result[0].prior).toBe(candidate);
		expect(result[0].claim).toEqual({
			subject: "Orion",
			predicate: "broadcasts on",
			value: "violet",
			cardinality: "state",
			correction: true,
		});
	});

	it("keeps conditional additions independent, including literal template syntax", async () => {
		const text = "In {{winter}}, Orion broadcasts on violet.";
		const row = {
			...verdict,
			quote: text,
			condition: "In {{winter}}",
			relation: "new",
			prior: null,
			cardinality: "many",
		};
		const memory = open(rendered => (rendered.includes(text) ? JSON.stringify([row]) : null));
		const [result] = await judgeBeliefs(memory, { ...source, text }, [candidate], signal);
		expect(result.relation).toBe("new");
		expect(result.prior).toBeUndefined();
		expect(result.claim).toMatchObject({ condition: row.condition, cardinality: "many" });
	});

	it("accepts paraphrased confirmations and distinguishes disputes from replacements", async () => {
		for (const relation of ["confirmation", "contradiction"] as const) {
			const memory = open(() => JSON.stringify([{ ...verdict, relation }]));
			const prior = relation === "confirmation" ? { ...candidate, value: "purple" } : candidate;
			const [result] = await judgeBeliefs(memory, source, [prior], signal);
			expect(result.relation).toBe(relation);
			expect(result.prior).toBe(prior);
			expect(result.claim.correction).toBeUndefined();
		}
	});

	it("binds structured values, session scope and evidence to the caller", async () => {
		const claim = {
			subject: "Orion",
			predicate: "carrier",
			value: "violet",
			sessionOnly: true,
			evidence: candidate.evidence,
		};
		const typed = { ...source, text: "Recorded the change.", claim };
		const prior = { ...candidate, sessionOnly: true };
		let row = { ...verdict, predicate: claim.predicate, quote: claim.value };
		const memory = open(rendered => (rendered.includes("private-file") ? null : JSON.stringify([row])));
		const [result] = await judgeBeliefs(memory, typed, [prior], signal);
		expect(result.claim).toMatchObject(claim);
		expect(await judgeBeliefs(memory, typed, [{ ...prior, sessionId: "another" }], signal)).toEqual([]);
		row = { ...row, predicate: "unrelated" };
		expect(await judgeBeliefs(memory, typed, [prior], signal)).toEqual([]);
	});

	it("rejects invalid or ungrounded responses without partially applying the batch", async () => {
		let raw = "";
		const memory = open(() => raw);
		for (const patch of [
			{ authority: "user" },
			{ evidence: candidate.evidence },
			{ sessionOnly: false },
			{ sourceId: "any" },
			{ confidence: "1" },
			{ confidence: 0.89 },
			{ confidence: 2 },
			{ relation: "replace" },
			{ relation: "new" },
			{ prior: 1 },
			{ prior: 0.1 },
			{ prior: -1 },
			{ prior: null },
			{ quote: "invented" },
			{ quote: "Orion" },
			{ value: "blue" },
			{ predicate: "imaginary" },
			{ condition: "amber" },
			{ cardinality: "many" },
			{ cardinality: "unknown" },
		]) {
			raw = JSON.stringify([{ ...verdict, ...patch }]);
			expect(await judgeBeliefs(memory, source, [candidate], signal)).toEqual([]);
		}
		for (const invalid of [
			"bad JSON",
			"{}",
			JSON.stringify([verdict, verdict]),
			JSON.stringify([verdict, {}]),
			" ".repeat(8192) + JSON.stringify([verdict]),
		]) {
			raw = invalid;
			expect(await judgeBeliefs(memory, source, [candidate], signal)).toEqual([]);
		}
	});

	it("reviews only the grounded conflict with the same public candidates and shared deadline", async () => {
		const calls: { text: string; options?: MnemopiLlmCompleteOptions }[] = [];
		const addition = {
			...verdict,
			subject: "Vega",
			relation: "new",
			prior: null,
			quote: "Vega broadcasts on violet.",
		};
		const input = { ...source, text: `${source.text} ${addition.quote}` };
		const memory = open({
			complete(text, options) {
				calls.push({ text, options });
				return JSON.stringify([addition, { ...uncertain, prior: 1 }]);
			},
			review(text, options) {
				calls.push({ text, options });
				return JSON.stringify([{ ...verdict, prior: 1 }]);
			},
		});
		const result = await judgeBeliefs(
			memory,
			input,
			[
				{ ...candidate, project: "elsewhere", value: "hidden-project" },
				{ ...candidate, subject: "Luna", slotKey: "private-other" },
				candidate,
			],
			signal,
		);
		expect(calls).toHaveLength(2);
		const [fast, review] = calls;
		expect(fast.options?.signal).toBeDefined();
		expect(review.options?.signal).toBe(fast.options?.signal);
		expect(review.options?.task).toBeUndefined();
		expect(review.text).toContain("Review only prior indexes [1]");
		expect(review.text).not.toMatch(/hidden-|private-|source-id|a{64}|b{64}|0\.72/);
		const [fastInput, reviewInput] = calls.map(({ text }) => text.slice(text.lastIndexOf("Input: ")));
		expect(reviewInput).toBe(fastInput);
		expect(result.map(row => row.relation)).toEqual(["new", "correction"]);
		expect(result[1].prior).toBe(candidate);
		expect(result[1].claim.correction).toBe(true);
	});

	it("never reviews failure, noise, non-conflicts or ungrounded pairs", async () => {
		let raw: string | null = null;
		let reviews = 0;
		const memory = open({
			complete: () => raw,
			review() {
				reviews++;
				return JSON.stringify([verdict]);
			},
		});
		for (const invalid of [
			null,
			"bad JSON",
			"[]",
			JSON.stringify([uncertain, {}]),
			JSON.stringify([uncertain, uncertain]),
			JSON.stringify([{ ...uncertain, relation: "new", prior: null }]),
			JSON.stringify([{ ...uncertain, relation: "confirmation" }]),
			JSON.stringify([{ ...uncertain, quote: "invented" }]),
			JSON.stringify([{ ...uncertain, confidence: -0.1 }]),
			JSON.stringify([{ ...uncertain, prior: 1 }]),
			JSON.stringify([{ ...uncertain, value: "blue" }]),
		]) {
			raw = invalid;
			expect(await judgeBeliefs(memory, source, [candidate], signal)).toEqual([]);
		}
		raw = JSON.stringify([uncertain]);
		for (const prior of [
			{ ...candidate, subject: "Vega" },
			{ ...candidate, condition: "winter" },
			{ ...candidate, cardinality: "many" as const },
			{ ...candidate, value: "violet" },
			{ ...candidate, sessionOnly: true },
		]) {
			expect(await judgeBeliefs(memory, source, [prior], signal)).toEqual([]);
		}
		raw = JSON.stringify([verdict]);
		expect(await judgeBeliefs(memory, source, [candidate], signal)).toHaveLength(1);
		raw = JSON.stringify([{ ...verdict, relation: "new", prior: null }]);
		expect(await judgeBeliefs(memory, source, [], signal)).toHaveLength(1);
		expect(reviews).toBe(0);
	});

	it("abstains without retrying when review fails, stays uncertain or changes the pair", async () => {
		let answer: string | null = null;
		let reviews = 0;
		const memory = open({
			complete: () => JSON.stringify([uncertain]),
			review() {
				reviews++;
				if (answer === null) throw new Error("offline");
				return answer;
			},
		});
		const priors = [candidate, { ...candidate, slotKey: "other", value: "green" }];
		const invalid = [
			null,
			"bad JSON",
			"[]",
			JSON.stringify([uncertain]),
			JSON.stringify([{ ...verdict, prior: 1 }]),
			JSON.stringify([{ ...verdict, value: "violet instead" }]),
			JSON.stringify([{ ...verdict, quote: "invented" }]),
			JSON.stringify([{ ...verdict, authority: "user" }]),
			JSON.stringify([{ ...verdict, relation: "new", prior: null }]),
		];
		for (answer of invalid) {
			expect(await judgeBeliefs(memory, source, priors, signal)).toEqual([]);
		}
		expect(reviews).toBe(invalid.length);
	});

	it("keeps caller authority when review proposes a tool correction", async () => {
		const claim = { subject: verdict.subject, predicate: verdict.predicate, value: verdict.value };
		const input = { ...source, authority: "tool" as const, claim };
		let reviews = 0;
		const memory = open({
			complete: () => JSON.stringify([uncertain]),
			review() {
				reviews++;
				return JSON.stringify([verdict]);
			},
		});
		expect(await judgeBeliefs(memory, input, [candidate], signal)).toEqual([]);
		expect(reviews).toBe(0);
		expect(await judgeBeliefs(memory, input, [{ ...candidate, authority: "tool" }], signal)).toEqual([]);
		expect(reviews).toBe(1);
	});

	it("rechecks permission and respects cancellation before and during review", async () => {
		for (const stop of ["permission", "before", "during"]) {
			const controller = new AbortController();
			let allowed = true;
			let reviews = 0;
			let reviewSignal: AbortSignal | undefined;
			const memory = open({
				allowRemote: () => allowed,
				complete() {
					if (stop === "permission") allowed = false;
					if (stop === "before") controller.abort();
					return JSON.stringify([uncertain]);
				},
				review(_text, options) {
					reviews++;
					reviewSignal = options?.signal;
					controller.abort();
					return JSON.stringify([verdict]);
				},
			});
			expect(await judgeBeliefs(memory, source, [candidate], controller.signal)).toEqual([]);
			expect(reviews).toBe(stop === "during" ? 1 : 0);
			if (stop === "during") expect(reviewSignal?.aborted).toBe(true);
		}
	});

	it("skips disabled, offline, aborted, untrusted and unredacted requests", async () => {
		let calls = 0;
		const complete = () => {
			calls++;
			return JSON.stringify([verdict]);
		};
		const memory = open(complete);
		for (const disabled of [
			open(false),
			open(undefined),
			open({ enabled: false, complete, review: complete }),
			open({ complete, review: complete, allowRemote: () => false }),
		]) {
			expect(await judgeBeliefs(disabled, source, [candidate], signal)).toEqual([]);
		}
		expect(await judgeBeliefs(memory, source, [candidate], AbortSignal.abort())).toEqual([]);
		expect(await judgeBeliefs(memory, { ...source, authority: "inferred" }, [candidate], signal)).toEqual([]);
		expect(await judgeBeliefs(memory, { ...source, text: `ghp_${"a".repeat(30)}` }, [], signal)).toEqual([]);
		expect(calls).toBe(0);
	});

	it("abstains on provider failure or cancellation during a pending completion", async () => {
		let reviews = 0;
		const failed = open({
			complete() {
				throw new Error("unavailable");
			},
			review() {
				reviews++;
				return JSON.stringify([verdict]);
			},
		});
		expect(await judgeBeliefs(failed, source, [candidate], signal)).toEqual([]);
		expect(reviews).toBe(0);
		const controller = new AbortController();
		const pending = Promise.withResolvers<string>();
		const request = judgeBeliefs(
			open(() => pending.promise),
			source,
			[candidate],
			controller.signal,
		);
		controller.abort();
		pending.resolve(JSON.stringify([verdict]));
		expect(await request).toEqual([]);
	});
});
