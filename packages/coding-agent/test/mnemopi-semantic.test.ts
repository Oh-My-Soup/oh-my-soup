import { describe, expect, it } from "bun:test";
import * as runtime from "@oh-my-soup/pi-mnemopi";
import { type BeliefClaim, BeliefLedger, type BeliefObservation } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import type { SemanticInput } from "../src/mnemopi/observations";
import { reconcileBeliefs } from "../src/mnemopi/semantic";

const bank = "travel";
const scope = { project: "harbor", sessionId: "one", authority: "user" } as const;
const commute: BeliefClaim = { subject: "Iris", predicate: "commute", value: "ferry", cardinality: "single" };
const correction = {
	subject: "Iris",
	predicate: "travels by",
	value: "rail",
	condition: null,
	cardinality: "single",
	relation: "correction",
	prior: 0,
	quote: "Iris no longer sails; Iris travels by rail.",
	confidence: 0.99,
};

function fixture(options: runtime.MnemopiOptions) {
	const memory = new runtime.Mnemopi({ dbPath: ":memory:", bank, sessionId: bank, reconcile: false, ...options });
	const ledger = new BeliefLedger(memory.db, bank);
	function source(sourceId: string, text: string): SemanticInput {
		memory.db.run(
			`INSERT INTO working_memory(id, session_id, content, source, timestamp, scope, metadata_json)
			VALUES (?, ?, ?, 'conversation', '2026-01-01T00:00:00.000Z', 'bank', ?)`,
			[sourceId, bank, text, JSON.stringify({ cwd: scope.project, session_id: scope.sessionId })],
		);
		return { ...scope, sourceId, text, sourceHash: Bun.SHA256.hash(text, "hex") };
	}
	return {
		memory,
		ledger,
		source,
		prior(sourceId: string, claim: BeliefClaim, context?: Partial<BeliefObservation>) {
			source(sourceId, `${claim.subject} ${claim.predicate} ${claim.value}`);
			ledger.observe({ ...scope, ...claim, sourceId, ...context });
		},
		run(input: SemanticInput, signal = new AbortController().signal) {
			return reconcileBeliefs(ledger, memory, input, signal, runtime);
		},
		decisions(...ids: string[]) {
			return ledger.decisions(ids, scope.sessionId, scope.project);
		},
		[Symbol.dispose]() {
			memory.close();
		},
	};
}

describe("Mnemopi semantic candidate retrieval", () => {
	it("ranks an older paraphrase above recent distractors, caches claims, and leaves negation to the judge", async () => {
		const batches: string[][] = [];
		const prompts: string[] = [];
		using f = fixture({
			noEmbeddings: false,
			embeddings: {
				async *provider(texts) {
					batches.push([...texts]);
					yield texts.map(text => (text.includes("ferry") || text.includes("rail") ? [1, 0] : [0, 1]));
				},
			},
			llm(prompt) {
				prompts.push(prompt);
				return prompts.length === 1 ? "[]" : JSON.stringify([correction]);
			},
		});
		f.prior("old", commute);
		for (let i = 0; i < 8; i++) f.prior(`other-${i}`, { ...commute, predicate: `itinerary_${i}`, value: "bus" });
		f.prior("private", { ...commute, value: "private" }, { project: "elsewhere" });
		f.prior("temporary", { ...commute, value: "temporary", sessionOnly: true });
		const first = "Iris may travel by rail.";
		await f.run(f.source("uncertain", first));
		expect(f.ledger.stats().superseded).toBe(0);
		expect(f.decisions("uncertain").size).toBe(0);
		await f.run(f.source("updated", correction.quote));
		expect(batches).toHaveLength(2);
		expect(batches[0][0]).toBe(first);
		expect(batches[0]).toContain("Iris commute ferry");
		expect(batches[0]).toHaveLength(10);
		expect(batches[1]).toEqual([correction.quote]);
		expect(prompts).toHaveLength(2);
		const { candidates } = JSON.parse(prompts[1].slice(prompts[1].lastIndexOf("Input: ") + 7));
		expect(candidates).toHaveLength(6);
		expect(candidates[0]).toMatchObject(commute);
		const decisions = f.decisions("old", "updated");
		expect(decisions.get("old")?.[0]).toMatchObject({ status: "superseded", supersededBy: "updated" });
		expect(decisions.get("updated")?.[0]).toMatchObject({ status: "active", value: "rail", correction: true });
	});

	it("extracts the first grounded assertion without embedding or double-counting a replay", async () => {
		let encodes = 0;
		using f = fixture({
			noEmbeddings: false,
			embeddings: {
				async *provider(texts) {
					encodes++;
					yield texts.map(() => [1]);
				},
			},
			llm: () => JSON.stringify([{ ...correction, relation: "new", prior: null }]),
		});
		const input = f.source("first", correction.quote);
		await f.run(input);
		await f.run(input);
		expect(encodes).toBe(0);
		expect(f.decisions("first").get("first")).toEqual([
			expect.objectContaining({ authority: "user", status: "active", value: "rail", correction: false }),
		]);
		expect(f.ledger.stats().confirmations).toBe(0);
	});

	it("falls back to lexical ranking without caching malformed, empty, or misaligned batches", async () => {
		let attempts = 0;
		const batches: string[][] = [];
		using f = fixture({
			noEmbeddings: false,
			embeddings: {
				async *provider(texts) {
					batches.push([...texts]);
					const rows = texts.map(() => [1, 0]);
					if (++attempts === 1) rows[0] = [Number.NaN, 0];
					if (attempts === 2) rows[1] = [1];
					if (attempts === 3) rows[1] = [0, 0];
					if (attempts === 4) rows.pop();
					yield rows;
				},
			},
			llm: () => (attempts === 4 ? JSON.stringify([correction]) : "[]"),
		});
		f.prior("old", commute);
		for (let i = 0; i < 8; i++) f.prior(`other-${i}`, { ...commute, subject: `person-${i}` });
		for (let i = 0; i < 4; i++) await f.run(f.source(`write-${i}`, correction.quote));
		expect(batches.map(batch => batch.length)).toEqual([10, 10, 10, 10]);
		expect(f.decisions("old").get("old")?.[0]).toMatchObject({ supersededBy: "write-3" });
	});

	it("keeps a structured correction in its original session and condition without a second vote", async () => {
		const batches: string[][] = [];
		const claim: BeliefClaim = {
			subject: "Iris",
			predicate: "travels by",
			value: "rail",
			condition: "winter",
			cardinality: "single",
			correction: true,
			sessionOnly: true,
		};
		using f = fixture({
			noEmbeddings: false,
			embeddings: {
				async *provider(texts) {
					batches.push([...texts]);
					yield texts.map(() => [1]);
				},
			},
			llm: () => JSON.stringify([{ ...correction, condition: "winter", quote: "rail" }]),
		});
		f.prior("default", commute);
		f.prior("summer", { ...commute, sessionOnly: true, condition: "summer" });
		f.prior("elsewhere", { ...commute, sessionOnly: true, condition: "winter" }, { sessionId: "two" });
		f.prior("winter", { ...commute, sessionOnly: true, condition: "winter" });
		const input = f.source("updated", "In winter Iris travels by rail.");
		f.ledger.observe({ ...scope, ...claim, sourceId: input.sourceId });
		await f.run({ ...input, sessionOnly: true, claim });
		expect(batches).toEqual([[input.text, "Iris commute ferry (winter)"]]);
		const decisions = f.decisions("updated", "default", "summer", "winter");
		expect(decisions.get("updated")).toEqual([
			expect.objectContaining({ status: "active", value: "rail", condition: "winter", sessionOnly: true }),
		]);
		expect(decisions.get("winter")?.[0].supersededBy).toBe("updated");
		expect(decisions.get("default")?.[0].status).toBe("active");
		expect(decisions.get("summer")?.[0].status).toBe("active");
		expect(f.ledger.stats().confirmations).toBe(0);
	});

	it("keeps tool proposals, stale inputs and disabled models out of both providers", async () => {
		let calls = 0;
		const complete = () => {
			calls++;
			return JSON.stringify([correction]);
		};
		for (const llm of [
			false,
			{ enabled: false, complete },
			{ allowRemote: () => false, complete },
			complete,
		] as const) {
			using f = fixture({
				llm,
				noEmbeddings: false,
				embeddings: {
					async *provider(texts) {
						calls++;
						yield texts.map(() => [1]);
					},
				},
			});
			f.prior("old", commute);
			const input = f.source("incoming", correction.quote);
			if (llm !== complete) await f.run(input);
			await f.run({ ...input, authority: "tool" });
			await f.run({ ...input, authority: "inferred" });
			await f.run({ ...input, sourceHash: "0".repeat(64) });
			await f.run(input, AbortSignal.abort());
			expect(f.ledger.stats().superseded).toBe(0);
		}
		expect(calls).toBe(0);
	});

	it("uses lexical context when offline blocks the encoder and abstains on incompatible classifications", async () => {
		let encodes = 0;
		let judgments = 0;
		using f = fixture({
			noEmbeddings: false,
			embeddings: {
				allowRemote: () => false,
				async *provider(texts) {
					encodes++;
					yield texts.map(() => [1]);
				},
			},
			llm() {
				judgments++;
				return JSON.stringify([correction, { ...correction, relation: "new", prior: null }]);
			},
		});
		f.prior("old", commute);
		await f.run(f.source("incoming", correction.quote));
		expect(encodes).toBe(0);
		expect(judgments).toBe(1);
		expect(f.decisions("incoming").size).toBe(0);
		expect(f.decisions("old").get("old")?.[0].status).toBe("active");
	});

	it("honors noEmbeddings and rejects an edited source while the judge is running", async () => {
		let encodes = 0;
		let judgments = 0;
		using f = fixture({
			noEmbeddings: true,
			embeddings: {
				async *provider(texts) {
					encodes++;
					yield texts.map(() => [1]);
				},
			},
			llm() {
				judgments++;
				f.memory.db.run("UPDATE working_memory SET content = 'Edited' WHERE id = 'incoming'");
				return JSON.stringify([correction]);
			},
		});
		f.prior("old", commute);
		await f.run(f.source("incoming", correction.quote));
		expect(encodes).toBe(0);
		expect(judgments).toBe(1);
		expect(f.decisions("incoming").size).toBe(0);
		expect(f.decisions("old").get("old")?.[0].status).toBe("active");
	});

	it("does not touch a closed bank or call the judge after cancellation during encoding", async () => {
		const controller = new AbortController();
		let judgments = 0;
		using f = fixture({
			noEmbeddings: false,
			embeddings: {
				async *provider(texts) {
					controller.abort();
					f.memory.close();
					yield texts.map(() => [1]);
				},
			},
			llm() {
				judgments++;
				return JSON.stringify([correction]);
			},
		});
		f.prior("old", commute);
		await f.run(f.source("incoming", correction.quote), controller.signal);
		expect(controller.signal.aborted).toBe(true);
		expect(judgments).toBe(0);
	});
});
