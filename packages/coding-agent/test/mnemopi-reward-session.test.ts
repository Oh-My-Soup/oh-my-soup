import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import { rewardMemoryKey, RewardSession } from "@oh-my-soup/pi-coding-agent/mnemopi/reward-session";
import type { MnemopiScopedMemoryHit } from "@oh-my-soup/pi-coding-agent/mnemopi/state";
import type { FileChangeReport } from "@oh-my-soup/pi-coding-agent/tools";
import type { RecallResult } from "@oh-my-soup/pi-mnemopi";
import { RewardLedger, type RewardMode, type RewardTarget } from "@oh-my-soup/pi-mnemopi/core/rewards";

const project = path.resolve("private-workspace");
const bank = "private-bank";
const file = "src/private-module.ts";
const old = "loadInitialValue()";
const helpful = "loadVerifiedValue()";
const alternate = "loadFallbackValue()";
const suite = "private-selection";

function target(row: RecallResult): RewardTarget {
	return { kind: "memory", key: rewardMemoryKey(bank, row.id, row.content) };
}

function fixture(db: Database) {
	const ledger = new RewardLedger(db, bank, project);
	const rows = new Map<string, MnemopiScopedMemoryHit>();
	function remember(id: string, span: string, score: number, source = "coding-agent-retain"): RecallResult {
		const content = `Use \`${span}\` here.`;
		rows.set(id, {
			bank,
			store: "working",
			invalidated: false,
			row: {
				id,
				content,
				source,
				timestamp: null,
				importance: 0.8,
				veracity: "tool",
				created_at: null,
				session_id: bank,
				memory_type: "fact",
				metadata: { cwd: project, session_id: "previous-author" },
			},
		});
		return { id, content, score, source, tier: "working", scope: "bank" };
	}
	function session(id = "private-session", mode: RewardMode = "shadow"): RewardSession {
		return new RewardSession(ledger, project, id, mode, key => rows.get(key) ?? null, bank);
	}
	function assigned(arm: "treatment" | "control", label: string): RewardSession {
		for (let i = 0; i < 256; i++) {
			const id = `${arm}-${label}-${i}`;
			if (ledger.arm("auto", id) === arm) return session(id, "auto");
		}
		throw new Error(`No ${arm} in ${ledger.stats("auto").phase}`);
	}
	const left = remember("private-first", alternate, 0.8);
	const right = remember("private-second", helpful, 0.799, "coding-agent-learn");
	function warm() {
		for (let i = 0; i < 12; i++) {
			ledger.settle(`warm-${i}`, ledger.predict([target(right)]), true, "shadow", `warm-${i % 4}`);
		}
	}
	return { ledger, rows, session, assigned, remember, left, right, warm };
}

function deliver(session: RewardSession, rows: RecallResult[]) {
	session.rank(rows);
	session.deliver(rows);
}

function edit(session: RewardSession, before: string | null, after: string, fileName = file, tool = "edit") {
	session.recordChange({ path: path.join(project, fileName), tool, before, after });
}

function verify(session: RewardSession, text: string, revision: string, passed = true) {
	edit(session, old, text);
	session.begin(file, text, revision, suite)!(passed);
}

describe("reward attribution at the journal/verification boundary", () => {
	it("learns once from a contiguous normalized chain, using predictions from before the test", () => {
		using db = new Database(":memory:");
		const { ledger, right, rows, session } = fixture(db);
		const rewards = session();
		rows.get(right.id)!.row.metadata = JSON.stringify({ cwd: project });
		deliver(rewards, [right]);
		edit(rewards, old, `\uFEFF${helpful}\r\n`);
		edit(rewards, `${helpful}\n`, `\uFEFF${helpful};\r\n`);
		const settle = rewards.begin(file, `${helpful};\n`, "private-revision", suite)!;
		expect(rewards.stats().outcomes).toBe(0);
		ledger.settle("parallel", ledger.predict([target(right)]), true, "shadow", "other");
		settle(true);
		settle(false);
		expect(rewards.begin(file, `${helpful};\n`, "other-revision", suite)).toBeUndefined();
		expect(rewards.stats()).toMatchObject({ outcomes: 2, successes: 2, memoryOutcomes: 2, lastError: 0.5 });
		expect(ledger.predict([target(right)])[0]!.expected).toBeCloseTo(0.7);
		const stored = db.serialize().toString("latin1");
		expect(stored).not.toContain("private-");
		expect(stored).not.toContain(helpful);
	});

	it("tags only a matching verified failure, not a baseline outcome, and credits a new repair separately", () => {
		using db = new Database(":memory:");
		const { session } = fixture(db);
		const rewards = session();
		const py = "src/work.py";
		rewards.observeFailure(py, old, suite, true);
		edit(rewards, old, alternate, py, "ast_edit");
		rewards.begin(py, alternate, "first", suite)!(false);
		rewards.observeFailure(py, alternate, suite, false);
		edit(rewards, alternate, helpful, py, "write");
		rewards.begin(py, helpful, "retry", suite)!(true);
		rewards.observeFailure(py, helpful, suite, false);
		edit(rewards, helpful, "different()", py);
		rewards.begin(py, "different()", "unrelated", "another-suite")!(true);
		const stats = rewards.stats();
		expect(stats).toMatchObject({ outcomes: 3, successes: 2, memoryOutcomes: 0 });
		const scores = new Map(stats.estimates.map(item => [item.key, item.expected]));
		expect(scores.get("ast_edit:py")).toBeLessThan(0.5);
		expect(scores.get("baseline-first:py")).toBeLessThan(0.5);
		expect(scores.get("write:py")).toBeGreaterThan(0.5);
		expect(scores.get("repair:py")).toBeGreaterThan(0.5);
		expect(scores.get("direct:py")).toBeGreaterThan(0.5);
	});

	it("rejects foreign, mixed, discontinuous, reverted and non-source reports even if final text matches", () => {
		using db = new Database(":memory:");
		const rewards = fixture(db).session();
		for (const name of ["../outside.ts", "tests/helper.ts", "src/work.spec.ts", "src/test_work.py", "package.json"]) {
			edit(rewards, old, helpful, name);
			expect(rewards.begin(name, helpful, "revision", suite)).toBeUndefined();
		}
		const base = { path: path.join(project, file), tool: "edit", before: old, after: alternate };
		const next = { ...base, before: alternate, after: helpful };
		const chains: FileChangeReport[][] = [
			[{ ...base, agent: { agent: "child" } }, next],
			[base, { ...next, tool: "task" }],
			[base, { ...next, tool: "write" }],
			[base, { ...next, before: "unknown()" }],
			[{ ...base, before: helpful }, next],
			[{ ...next, before: helpful }],
			[base, { ...next, after: null }, { ...next, before: null }],
			[base],
		];
		for (const chain of chains) {
			for (const report of chain) rewards.recordChange(report);
			expect(rewards.begin(file, helpful, "revision", suite)).toBeUndefined();
		}
		expect(rewards.begin(file, alternate, "later", suite)).toBeUndefined();
		edit(rewards, null, helpful, file, "write");
		rewards.begin(file, helpful, "created", suite)!(true);
		expect(rewards.stats().estimates).toContainEqual(expect.objectContaining({ key: "write:ts", samples: 1 }));
	});

	it("discards superseded, abandoned, closed and disabled work without consuming a later mutation", () => {
		using db = new Database(":memory:");
		const { session, ledger } = fixture(db);
		const rewards = session();
		edit(rewards, old, alternate);
		const stale = rewards.begin(file, alternate, "old", suite)!;
		edit(rewards, alternate, helpful);
		stale(false);
		const current = rewards.begin(file, helpful, "new", suite)!;
		rewards.close();
		current(true);
		const next = session("another");
		expect(next.begin(file, helpful, "new", suite)).toBeUndefined();
		edit(next, old, helpful);
		next.begin(file, helpful, "aborted", suite);
		expect(next.begin(file, helpful, "rerun", suite)).toBeUndefined();
		const off = session("disabled", "off");
		edit(off, old, helpful);
		expect(off.begin(file, helpful, "off", suite)).toBeUndefined();
		expect(ledger.stats("shadow").outcomes).toBe(0);
	});

	it("counts one observation per check kind but does not choose between lessons in a batch", async () => {
		using db = new Database(":memory:");
		const { session, left, right } = fixture(db);
		const rewards = session();
		deliver(rewards, [left, right]);
		edit(rewards, old, helpful);
		const sources = new Map([[file, helpful]]);
		const build = { kind: "build", weight: 0.3, eligible: false } as const;
		const stale = rewards.beginObservation(sources, "build", build)!;
		await rewards.beginObservation(sources, "build", build)!(true);
		await stale(false);
		expect(rewards.stats()).toMatchObject({ outcomes: 1, memoryOutcomes: 1, eligibleMemoryOutcomes: 0 });
		const second = "src/worker.ts";
		edit(rewards, old, alternate, second);
		sources.set(second, alternate);
		await rewards.beginObservation(sources, "tests", { kind: "test", weight: 0.4, eligible: false })!(true);
		expect(rewards.begin(file, helpful, "already-tested", "tests")).toBeUndefined();
		expect(rewards.stats()).toMatchObject({
			outcomes: 2,
			successes: 2,
			memoryOutcomes: 1,
			eligibleMemoryOutcomes: 0,
		});
	});

	it("credits a single lesson once across verified files, never by dropping an already checked alternative", async () => {
		using db = new Database(":memory:");
		const { ledger, session, left, right } = fixture(db);
		const rewards = session();
		deliver(rewards, [left, right]);
		const second = "src/worker.ts";
		const sources = new Map([
			[file, helpful],
			[second, `return ${helpful};`],
		]);
		for (const [name, source] of sources) edit(rewards, old, source, name);
		const test = { kind: "test", weight: 0.4, eligible: false } as const;
		await rewards.beginObservation(sources, suite, test)!(false);
		expect(ledger.predict([target(right)])[0]!.expected).toBeCloseTo(0.472);
		const third = "src/reader.ts";
		edit(rewards, old, alternate, third);
		sources.set(third, alternate);
		await rewards.beginObservation(sources, suite, test)!(true);
		expect(rewards.stats()).toMatchObject({
			outcomes: 2,
			successes: 1,
			memoryOutcomes: 1,
			eligibleMemoryOutcomes: 0,
		});
		expect(ledger.predict([target(left)])[0]!.expected).toBe(0.5);
	});

	it("discards semantic credit when a lesson is forgotten while its vector match is pending", async () => {
		using db = new Database(":memory:");
		const { ledger, rows, right } = fixture(db);
		const decision = Promise.withResolvers<number>();
		const rewards = new RewardSession(
			ledger,
			project,
			"live",
			"auto",
			id => rows.get(id) ?? null,
			bank,
			() => decision.promise,
		);
		deliver(rewards, [right]);
		edit(rewards, old, "return getFreshData();");
		const finish = rewards.begin(file, "return getFreshData();", "paraphrase", suite)!;
		const completed = finish(true);
		rewards.forget(right.id, right.content);
		decision.resolve(0);
		await completed;
		expect(rewards.stats()).toMatchObject({ outcomes: 1, successes: 1, memoryOutcomes: 0 });
		expect(ledger.predict([target(right)])[0]!.expected).toBe(0.5);
	});
});

describe("memory reward eligibility", () => {
	it("requires this session's committed, intact delivery before the edit; replay cannot restore a cut row", () => {
		using db = new Database(":memory:");
		const { session, right } = fixture(db);
		const first = session();
		const second = session("another");
		const page = [right];
		first.rank(page);
		second.deliver(page);
		verify(second, helpful, "foreign");
		verify(first, helpful, "not-delivered");
		first.deliver(page, [{ id: right.id, cut: true }]);
		first.deliver(page);
		verify(first, helpful, "cut");
		edit(first, old, helpful);
		deliver(first, [right]);
		first.begin(file, helpful, "late", suite)!(true);
		expect(first.stats()).toMatchObject({ outcomes: 4, memoryOutcomes: 0 });
	});

	it("does not replay a completed verification after the reward bank becomes writable again", () => {
		using db = new Database(":memory:");
		const { session, right } = fixture(db);
		const rewards = session();
		deliver(rewards, [right]);
		edit(rewards, old, helpful);
		const settle = rewards.begin(file, helpful, "read-only", suite)!;
		db.exec("PRAGMA query_only = ON");
		settle(false);
		db.exec("PRAGMA query_only = OFF");
		settle(false);
		verify(rewards, helpful, "writable");
		expect(rewards.stats()).toMatchObject({ outcomes: 1, successes: 1, memoryOutcomes: 1 });
	});

	it("abstains on two introduced memories, reused code, plain prose, short spans or inexact code", () => {
		using db = new Database(":memory:");
		const { session, left, right, remember } = fixture(db);
		const rewards = session();
		deliver(rewards, [left, right, remember("short", "add(x)", 0.4), remember("prose", "use this method", 0.3)]);
		verify(rewards, `${helpful}; ${alternate}`, "two");
		edit(rewards, helpful, "changed()");
		edit(rewards, "changed()", `${helpful}; changed()`);
		rewards.begin(file, `${helpful}; changed()`, "reused", suite)!(true);
		verify(rewards, "add(x); // use this method\nloadVerifiedValue(1)", "inexact");
		verify(rewards, `// ${helpful}\nconst log = "${alternate}";\npre${helpful}`, "not-code");
		edit(rewards, old, helpful);
		deliver(rewards, [remember("duplicate", helpful, 0.6)]);
		edit(rewards, helpful, `${helpful};`);
		rewards.begin(file, `${helpful};`, "between-edits", suite)!(true);
		verify(rewards, helpful, "shared");
		expect(rewards.stats()).toMatchObject({ outcomes: 6, memoryOutcomes: 0 });
	});

	it("does not infer adoption from names, declarations, examples, formatting or conflicting new calls", () => {
		using db = new Database(":memory:");
		const { session, remember, right } = fixture(db);
		const rewards = session();
		const name = "resolveStorageAlias";
		deliver(rewards, [remember("resolver", name, 0.9), right]);
		verify(rewards, `import { ${name} } from "./paths";`, "import");
		verify(rewards, `export function ${name}(path) { return path; }`, "declaration");
		verify(rewards, `const doc = \`Example:\n${name}(path)\`;\n/*\n${name}(path)\n*/`, "example");
		verify(rewards, `return pre${name}(path);`, "substring");
		verify(rewards, `${helpful}; return ${name}(path);`, "strong-and-weak");
		edit(rewards, "loadVerifiedValue ( )", helpful);
		rewards.begin(file, helpful, "format", suite)!(true);
		expect(rewards.stats()).toMatchObject({ outcomes: 6, memoryOutcomes: 0 });
	});

	it("revalidates the stored version before and after execution and forgets only that score", () => {
		using db = new Database(":memory:");
		const { session, right, rows, ledger } = fixture(db);
		const rewards = session();
		deliver(rewards, [right]);
		verify(rewards, helpful, "learned");
		const stored = rows.get(right.id)!;
		stored.row.content = "edited";
		verify(rewards, helpful, "stale");
		stored.row.content = right.content;
		edit(rewards, old, helpful);
		const settle = rewards.begin(file, helpful, "pending", suite)!;
		stored.invalidated = true;
		settle(false);
		expect(ledger.predict([target(right)])[0]!.expected).toBeCloseTo(0.6);
		stored.invalidated = false;
		edit(rewards, old, helpful);
		const forgotten = rewards.begin(file, helpful, "forgotten", suite)!;
		rewards.forget(right.id, right.content);
		forgotten(true);
		expect(ledger.predict([target(right)])[0]!.expected).toBe(0.5);
		expect(rewards.stats()).toMatchObject({ outcomes: 4, memoryOutcomes: 1 });
	});

	it("keeps out-of-project, non-tool, projected, disputed and scoped rows out of ranking and credit", () => {
		using db = new Database(":memory:");
		const { assigned, warm, rows, left, right } = fixture(db);
		warm();
		const rewards = assigned("treatment", "scope");
		const hit = rows.get(right.id)!;
		const invalid: MnemopiScopedMemoryHit[] = [
			{ ...hit, bank: "other" },
			{ ...hit, store: "episodic" },
			{ ...hit, invalidated: true },
			{ ...hit, row: { ...hit.row, veracity: "stated" } },
			{ ...hit, row: { ...hit.row, session_id: "other" } },
			{ ...hit, row: { ...hit.row, metadata: { cwd: path.dirname(project) } } },
			{ ...hit, row: { ...hit.row, metadata: { cwd: project, beliefGlobal: true } } },
			{ ...hit, row: { ...hit.row, metadata: { cwd: project, belief: { evidence: {} } } } },
		];
		for (const entry of invalid) {
			rows.set(right.id, entry);
			deliver(rewards, [left, right]);
		}
		rows.set(right.id, hit);
		for (const fields of [
			{ scope: "session" },
			{ source: "user" },
			{ tier: "fact" },
			{ truncated: true },
			{ content: `[Disputed] ${right.content}` },
		]) {
			deliver(rewards, [left, { ...right, ...fields }]);
		}
		verify(rewards, helpful, "excluded");
		expect(rewards.stats()).toMatchObject({ outcomes: 13, memoryOutcomes: 12, proposed: 0, applied: 0 });
	});
});

describe("bounded reward policy", () => {
	it("discounts distinctive identifier reuse without consuming the session's first trial result", () => {
		using db = new Database(":memory:");
		const { assigned, ledger, remember, right, warm } = fixture(db);
		warm();
		const rewards = assigned("treatment", "indirect");
		const lesson = remember("identifier", "resolveStorageAlias", 0.8);
		deliver(rewards, [lesson, right]);
		verify(rewards, "return resolveStorageAlias (path);", "indirect", false);
		expect(ledger.predict([target(lesson)])[0]!.expected).toBeCloseTo(0.44);
		expect(rewards.stats()).toMatchObject({ memoryOutcomes: 13, eligibleMemoryOutcomes: 12, treatment: 0 });
		verify(rewards, helpful, "direct");
		expect(rewards.stats()).toMatchObject({ memoryOutcomes: 14, eligibleMemoryOutcomes: 13, treatment: 1 });
	});

	it("reports counterfactual swaps only on full delivery in cold auto and shadow, never on mere ranking", () => {
		using db = new Database(":memory:");
		const { session, left, right, warm } = fixture(db);
		const cold = session("cold", "auto");
		deliver(cold, [right]);
		verify(cold, helpful, "first");
		const page = [left, right];
		cold.rank(page);
		expect(cold.stats().proposed).toBe(0);
		cold.deliver(page, [{ id: left.id }]);
		expect(cold.stats().proposed).toBe(0);
		deliver(cold, page);
		expect(page).toEqual([left, right]);
		expect(cold.stats()).toMatchObject({ phase: "shadow", proposed: 1, applied: 0 });
		warm();
		const shadow = session();
		deliver(shadow, page);
		expect(page).toEqual([left, right]);
		expect(shadow.stats()).toMatchObject({ proposed: 2, applied: 0, control: 0, treatment: 0 });
	});

	it("compares only delivered pair outcomes, preserves holdouts and moves at most one near neighbor even when active", () => {
		using db = new Database(":memory:");
		const { assigned, left, right, remember, warm } = fixture(db);
		warm();
		const third = remember("other", "loadOtherValue()", 0.798);
		const unrelated = assigned("treatment", "unrelated");
		deliver(unrelated, [left, right, third]);
		verify(unrelated, "loadOtherValue()", "third");
		expect(unrelated.stats()).toMatchObject({ phase: "trial", memoryOutcomes: 13, treatment: 0 });
		for (let i = 0; i < 20; i++) {
			const treatment = assigned("treatment", `win-${i}`);
			const control = assigned("control", `loss-${i}`);
			for (const session of [treatment, control]) {
				const page = [left, right];
				deliver(session, page);
				expect(page[0]).toBe(session === treatment ? right : left);
				verify(session, session === treatment ? helpful : alternate, session.sessionId, session === treatment);
			}
		}
		const active = assigned("treatment", "active");
		expect(active.stats()).toMatchObject({ phase: "active", treatment: 20, control: 20, treatmentWins: 20 });
		const wide = [{ ...left, score: 0.84 }, right];
		deliver(active, wide);
		expect(wide[0]!.id).toBe(left.id);
		const fourth = remember("fourth", "loadFourthValue()", 0.797);
		const page = [left, right, fourth, { ...third, score: 0.796 }];
		deliver(active, page);
		expect(page.map(row => [row.id, row.score])).toEqual([
			[right.id, 0.799],
			[left.id, 0.8],
			[fourth.id, 0.797],
			[third.id, 0.796],
		]);
	});
});
