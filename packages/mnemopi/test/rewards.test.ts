import { describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { type RewardArm, RewardLedger, type RewardTarget } from "@oh-my-soup/pi-mnemopi/core/rewards";
import { openDatabase } from "@oh-my-soup/pi-mnemopi/db";

const day = 24 * 60 * 60 * 1000;
const tool: RewardTarget = { kind: "tool", key: "edit:ts" };
const strategy: RewardTarget = { kind: "strategy", key: "repair:ts" };
const memory: RewardTarget = { kind: "memory", key: Bun.SHA256.hash("shared-bank/id/original content", "hex") };

function record(ledger: RewardLedger, attempt: string, session: string, passed: boolean, arm: RewardArm, now = 0) {
	return ledger.settle(attempt, ledger.predict([memory], now), passed, arm, session, now);
}

function warm(ledger: RewardLedger, now = 0) {
	for (let i = 0; i < 12; i++) record(ledger, `warm-${i}`, `shadow-${i % 4}`, true, "shadow", now);
}

// Route real session IDs through assignment rather than supplying the arm we want to settle.
function assigned(ledger: RewardLedger, arm: "control" | "treatment", label: string, now = 0): string {
	for (let i = 0; i < 256; i++) {
		const id = `${label}-${arm}-${i}`;
		if (ledger.arm("auto", id, now) === arm) return id;
	}
	throw new Error(`No ${arm} session in ${ledger.stats("auto", now).phase}`);
}

function trialResult(ledger: RewardLedger, arm: "control" | "treatment", label: string, passed: boolean, now = 0) {
	const id = assigned(ledger, arm, label, now);
	ledger.exposure(arm);
	record(ledger, id, id, passed, arm, now);
	return id;
}

function promote(ledger: RewardLedger) {
	warm(ledger);
	for (let i = 0; i < 20; i++) {
		trialResult(ledger, "treatment", `win-${i}`, true);
		trialResult(ledger, "control", `loss-${i}`, false);
	}
}

describe("verified reward ledger", () => {
	test("upgrading a test-only ledger preserves its trial, replay barrier and first sample per session", () => {
		using db = openDatabase(":memory:");
		const prior = new RewardLedger(db, "bank", "/repo");
		warm(prior);
		const id = trialResult(prior, "treatment", "old", true);
		// Recreate the pre-evidence schema with real assignments, scores and hashed attempts.
		db.exec(`
			ALTER TABLE reward_outcomes DROP COLUMN kind;
			ALTER TABLE reward_outcomes DROP COLUMN weight;
			ALTER TABLE reward_outcomes DROP COLUMN eligible;
		`);
		const ledger = new RewardLedger(db, "bank", "/repo");
		expect(ledger.arm("auto", id, 0)).toBe("treatment");
		expect(record(ledger, id, "different", false, "shadow")).toBe(false);
		expect(ledger.predict([memory], 0)[0].expected).toBeCloseTo(1 - 0.5 * 0.8 ** 13, 8);
		record(ledger, "later", id, false, "treatment");
		const reopened = new RewardLedger(db, "bank", "/repo");
		expect(reopened.stats("auto", 0)).toMatchObject({
			phase: "trial",
			eligibleMemoryOutcomes: 14,
			byKind: [{ kind: "test", outcomes: 14, successes: 13 }],
			treatment: 1,
			treatmentWins: 1,
		});
	});

	test("check and attribution confidence scale only their own prediction updates, including after decay", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		const targets: RewardTarget[] = [
			memory,
			{ kind: "tool", key: "task:ts" },
			{ kind: "strategy", key: "delegated:ts" },
		];
		const predictions = ledger.predict(targets, 0);
		predictions[0].weight = 0.5;
		ledger.settle("build", predictions, true, "shadow", "s", 0, { kind: "build", weight: 0.5, eligible: true });
		expect(record(ledger, "build", "other", false, "shadow")).toBe(false);
		expect(ledger.predict(targets, 0).map(row => row.expected)).toEqual([0.525, 0.55, 0.55]);
		const now = 30 * day;
		ledger.settle("typecheck", ledger.predict(targets, now), false, "shadow", "s", now, {
			kind: "typecheck",
			weight: 0.25,
			eligible: false,
		});
		const after = ledger.predict(targets, now);
		expect(after[0].expected).toBeCloseTo(0.486875, 8);
		expect(after[1].expected).toBeCloseTo(0.49875, 8);
		expect(after[2].expected).toBeCloseTo(0.49875, 8);
		expect(ledger.stats("shadow", now)).toMatchObject({
			memoryOutcomes: 2,
			eligibleMemoryOutcomes: 0,
			byKind: [
				{ kind: "build", outcomes: 1, successes: 1 },
				{ kind: "typecheck", outcomes: 1, successes: 0 },
			],
		});
	});

	test("invalid confidence cannot amplify, reverse or poison a score or consume the attempt", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		const predictions = ledger.predict([memory], 0);
		for (const weight of [0, -1, 1.1, Number.NaN]) {
			const evidence = { kind: "test", weight, eligible: true } as const;
			expect(ledger.settle("check", predictions, true, "shadow", "s", 0, evidence)).toBe(false);
		}
		predictions[0].weight = 2;
		expect(ledger.settle("check", predictions, true, "shadow", "s", 0)).toBe(false);
		expect(record(ledger, "check", "s", true, "shadow")).toBe(true);
		expect(ledger.predict([memory], 0)[0].expected).toBeCloseTo(0.6, 8);
	});

	test("expected successes surprise less, failures reverse the estimate, and evidence decays toward neutral", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		const value = (now = 0) => ledger.predict([memory], now)[0].expected;
		expect(value()).toBe(0.5);
		record(ledger, "1", "session", true, "shadow");
		expect(value()).toBeCloseTo(0.6, 8);
		expect(ledger.stats("shadow", 0).lastError).toBe(0.5);
		record(ledger, "2", "session", true, "shadow");
		expect(value()).toBeCloseTo(0.68, 8);
		expect(ledger.stats("shadow", 0).lastError).toBeCloseTo(0.4, 8);
		record(ledger, "3", "session", false, "shadow");
		expect(ledger.stats("shadow", 0).lastError).toBeCloseTo(-0.68, 8);
		record(ledger, "4", "session", false, "shadow");
		expect(value()).toBeCloseTo(0.4352, 8);
		record(ledger, "5", "session", true, "shadow");
		expect(value()).toBeCloseTo(0.54816, 8);
		expect(value(30 * day)).toBeCloseTo(0.52408, 8);
		record(ledger, "6", "session", false, "shadow", 30 * day);
		expect(value(30 * day)).toBeCloseTo(0.419264, 8);
	});

	test("concurrent completions add each frozen pre-test error to the latest score, bounded to a probability", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		record(ledger, "warm", "one", true, "shadow");
		const prediction = ledger.predict([tool, memory, strategy], 0);
		record(ledger, "other", "two", false, "shadow");
		ledger.settle("original", prediction, true, "shadow", "one", 0);
		expect(ledger.stats("shadow", 0).lastError).toBeCloseTo(1.4 / 3, 8);
		const after = ledger.predict([strategy, memory, tool], 0);
		expect(after[0].expected).toBeCloseTo(0.6, 8);
		expect(after[1].expected).toBeCloseTo(0.56, 8);
		expect(after[2].expected).toBeCloseTo(0.6, 8);
		for (let i = 0; i < 10; i++) ledger.settle(`pass-${i}`, prediction, true, "shadow", "one", 0);
		expect(ledger.predict([memory], 0)[0].expected).toBe(1);
		for (let i = 0; i < 10; i++) ledger.settle(`fail-${i}`, prediction, false, "shadow", "one", 0);
		expect(ledger.predict([memory], 0)[0].expected).toBe(0);
	});

	test("a restart rejects replay across sessions without persisting identities, attempts or untrusted labels", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "mnemopi-rewards-"));
		try {
			const file = path.join(dir, "memory.db");
			const attempt = "sensitive-command --secret";
			const bank = "sensitive-bank";
			const session = "sensitive-session";
			{
				using db = openDatabase(file);
				const ledger = new RewardLedger(db, bank, dir);
				const invalid = ledger.predict([{ kind: "tool", key: "edit:sensitive-filename" }], 0);
				expect(ledger.settle(attempt, invalid, true, "shadow", session, 0)).toBe(false);
				const untrusted = { kind: "sensitive-kind" as "test", weight: 1, eligible: true };
				expect(ledger.settle(attempt, ledger.predict([tool], 0), true, "shadow", session, 0, untrusted)).toBe(
					false,
				);
				expect(ledger.settle(attempt, ledger.predict([memory, tool], 0), true, "shadow", session, 0)).toBe(true);
			}
			using db = openDatabase(file);
			const ledger = new RewardLedger(db, bank, path.join(dir, "child", ".."));
			expect(record(ledger, attempt, "different", false, "shadow")).toBe(false);
			expect(ledger.stats("shadow", 0)).toMatchObject({
				outcomes: 1,
				memoryOutcomes: 1,
				successes: 1,
				estimates: [{ ...tool, expected: 0.6, samples: 1 }],
			});
			expect(ledger.predict([memory], 0)[0].expected).toBeCloseTo(0.6);
			const stored = db.serialize().toString("latin1");
			expect(stored).not.toContain("sensitive-");
			expect(stored).not.toContain(path.basename(dir));
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("banks and projects isolate scores and attempts; forgetting a shared memory clears only that exact version", () => {
		using db = openDatabase(":memory:");
		RewardLedger.forget(db, memory.key);
		expect(db.query("SELECT name FROM sqlite_master WHERE name LIKE 'reward_%'").all()).toEqual([]);
		const first = new RewardLedger(db, "shared", "/one");
		const second = new RewardLedger(db, "shared", "/two");
		const other = new RewardLedger(db, "local", "/one");
		record(first, "same", "s", true, "shadow");
		expect(second.predict([memory], 0)[0].expected).toBe(0.5);
		expect(other.stats("shadow", 0).outcomes).toBe(0);
		expect(record(second, "same", "s", false, "shadow")).toBe(true);
		expect(first.predict([memory], 0)[0].expected).toBeCloseTo(0.6);
		expect(second.predict([memory], 0)[0].expected).toBeCloseTo(0.4);
		const edited = { ...memory, key: Bun.SHA256.hash("shared-bank/id/edited content", "hex") };
		second.settle("edited", second.predict([edited, tool], 0), true, "shadow", "s", 0);
		first.forget(memory.key);
		expect(first.predict([memory], 0)[0].expected).toBe(0.5);
		expect(second.predict([memory, edited, tool], 0).map(row => row.expected)).toEqual([0.5, 0.6, 0.6]);
	});

	test("bounded history retains recent deduplication and drops the least recently updated scores", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		warm(ledger);
		const assignedSession = trialResult(ledger, "treatment", "long-session", true);
		const target = (i: number): RewardTarget => ({ kind: "memory", key: Bun.SHA256.hash(String(i), "hex") });
		for (let i = 0; i <= 2048; i++) {
			ledger.settle(String(i), ledger.predict([target(i)], i), i !== 0, "shadow", "session", i);
		}
		expect(record(ledger, "1", "new", false, "shadow", 2048)).toBe(false);
		expect(ledger.stats("shadow", 2048)).toMatchObject({ outcomes: 2048, successes: 2048, memoryOutcomes: 2048 });
		const scores = ledger.predict([target(1536), target(1537)], 2048);
		expect(scores[0].expected).toBe(0.5);
		expect(scores[1].expected).toBeCloseTo(0.6);
		record(ledger, "later pair", assignedSession, true, "treatment", 2048);
		expect(ledger.stats("auto", 2048).treatment).toBe(0);
	});
});

describe("opt-in ranking holdouts", () => {
	test("only high-confidence linked tests unlock a trial, even if weaker checks request eligibility", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		for (let i = 0; i < 11; i++) record(ledger, `warm-${i}`, `s-${i % 4}`, true, "shadow");
		for (const kind of ["build", "typecheck", "diagnostics"] as const) {
			ledger.settle(kind, ledger.predict([memory], 0), true, "shadow", "s", 0, { kind, weight: 1, eligible: true });
		}
		ledger.settle("weak", ledger.predict([memory], 0), true, "shadow", "s", 0, {
			kind: "test",
			weight: 0.74,
			eligible: true,
		});
		ledger.settle("excluded", ledger.predict([memory], 0), true, "shadow", "s", 0, {
			kind: "test",
			weight: 1,
			eligible: false,
		});
		const semantic = ledger.predict([tool, memory], 0);
		semantic[1].weight = 0.8;
		ledger.settle("semantic", semantic, true, "shadow", "s", 0, { kind: "test", weight: 0.9, eligible: true });
		expect(ledger.arm("auto", "cold", 0)).toBe("shadow");
		expect(ledger.stats("auto", 0)).toMatchObject({ memoryOutcomes: 17, eligibleMemoryOutcomes: 11 });
		ledger.settle("strong", ledger.predict([memory], 0), true, "shadow", "s", 0, {
			kind: "test",
			weight: 0.75,
			eligible: true,
		});
		expect(ledger.arm("auto", "ready", 0)).not.toBe("shadow");
		expect(ledger.stats("auto", 0)).toMatchObject({ phase: "trial", eligibleMemoryOutcomes: 12 });
	});

	test("only fresh linked outcomes across sessions can unlock a trial, never exposures or tool outcomes", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		warm(ledger);
		const now = 30 * day;
		for (let i = 0; i < 20; i++) {
			ledger.exposure("shadow");
			ledger.settle(`unlinked-${i}`, ledger.predict([tool, strategy], now), true, "treatment", `fake-${i}`, now);
			record(ledger, `single-${i}`, "one", true, "shadow", now);
		}
		expect(ledger.arm("auto", "cold", now)).toBe("shadow");
		for (const id of ["two", "three", "four"]) record(ledger, id, id, true, "shadow", now);
		expect(ledger.arm("off", "new", now)).toBe("shadow");
		expect(ledger.arm("shadow", "new", now)).toBe("shadow");
		expect(ledger.stats("auto", now)).toMatchObject({
			phase: "shadow",
			proposed: 20,
			applied: 0,
			memoryOutcomes: 35,
			treatment: 0,
		});
		const treated = assigned(ledger, "treatment", "new", now);
		expect(ledger.arm("shadow", treated, now)).toBe("shadow");
		expect(ledger.arm("off", treated, now)).toBe("shadow");
		expect(ledger.arm("auto", "cold", now)).toBe("shadow");
		expect(ledger.stats("auto", now).phase).toBe("trial");
	});

	test("the first eligible pair outcome counts once per assigned session, not the first edit or a replay", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		warm(ledger);
		const id = assigned(ledger, "treatment", "assigned");
		ledger.exposure("treatment");
		ledger.settle("tool", ledger.predict([tool], 0), true, "treatment", id, 0);
		record(ledger, "wrong arm", id, false, "control");
		record(ledger, "not assigned", "outsider", true, "treatment");
		record(ledger, "not pair", id, true, "shadow");
		ledger.settle("diagnostics", ledger.predict([memory], 0), true, "treatment", id, 0, {
			kind: "diagnostics",
			weight: 1,
			eligible: true,
		});
		const semantic = ledger.predict([memory], 0);
		semantic[0].weight = 0.5;
		ledger.settle("semantic", semantic, true, "treatment", id, 0);
		const strong = ledger.predict([memory], 0);
		strong[0].weight = 0.85;
		ledger.settle("first pair", strong, false, "treatment", id, 0, { kind: "test", weight: 0.9, eligible: true });
		const reopened = new RewardLedger(db, "bank", "/repo");
		expect(reopened.arm("auto", id, 0)).toBe("treatment");
		record(reopened, "next pair", id, true, "treatment");
		expect(reopened.stats("auto", 0)).toMatchObject({
			outcomes: 20,
			memoryOutcomes: 19,
			eligibleMemoryOutcomes: 17,
			proposed: 1,
			applied: 1,
			control: 0,
			treatment: 1,
			treatmentWins: 0,
		});
	});

	test("a noisy lead without separated intervals cannot promote, even with many successful treatments", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		warm(ledger);
		for (let i = 0; i < 20; i++) {
			trialResult(ledger, "treatment", String(i), true);
			trialResult(ledger, "control", String(i), i >= 3);
		}
		expect(ledger.stats("auto", 0)).toMatchObject({ phase: "trial", treatmentWins: 20, controlWins: 17 });
	});

	test("promotion requires both holdouts and preserves prior assignments; recent losses override old wins", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		warm(ledger);
		for (let i = 0; i < 20; i++) trialResult(ledger, "treatment", String(i), true);
		for (let i = 0; i < 19; i++) trialResult(ledger, "control", String(i), false);
		expect(ledger.stats("auto", 0)).toMatchObject({ phase: "trial", control: 19, treatment: 20 });
		const held = trialResult(ledger, "control", "last", false);
		expect(ledger.stats("auto", 0)).toMatchObject({ phase: "active", controlWins: 0, treatmentWins: 20 });
		expect(ledger.arm("auto", held, 0)).toBe("control");
		const sticky = assigned(ledger, "treatment", "sticky");
		for (let i = 0; i < 8; i++) trialResult(ledger, "treatment", `regression-${i}`, false);
		// Passing builds cannot hide the recent test losses or avert rollback.
		for (let i = 0; i < 8; i++) {
			const id = assigned(ledger, "treatment", `build-${i}`);
			ledger.settle(id, ledger.predict([memory], 0), true, "treatment", id, 0, {
				kind: "build",
				weight: 1,
				eligible: true,
			});
		}
		trialResult(ledger, "control", "regression", true);
		expect(ledger.arm("auto", sticky, 0)).toBe("shadow");
		expect(ledger.stats("auto", 0)).toMatchObject({ phase: "shadow", rollbacks: 1, control: 0, treatment: 0 });
		record(ledger, "late previous trial", sticky, true, "treatment");
		ledger.settle("new build", ledger.predict([memory], 0), true, "shadow", "new", 0, {
			kind: "build",
			weight: 1,
			eligible: true,
		});
		for (let i = 0; i < 11; i++) record(ledger, `fresh-${i}`, `new-${i}`, true, "shadow");
		expect(ledger.arm("auto", "early", 0)).toBe("shadow");
		record(ledger, "fresh-11", "new-11", true, "shadow");
		assigned(ledger, "treatment", "retry");
		expect(ledger.stats("auto", 0)).toMatchObject({ phase: "trial", rollbacks: 1, control: 0, treatment: 0 });
	});

	test("fresh controls cannot keep a stale treatment active or warm a replacement trial", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		promote(ledger);
		for (let i = 0; i < 20; i++) trialResult(ledger, "control", `fresh-${i}`, false, 29 * day);
		expect(ledger.stats("auto", 29 * day).phase).toBe("active");
		const pending = assigned(ledger, "treatment", "pending", 29 * day);
		record(ledger, "late", pending, true, "treatment", 30 * day);
		expect(ledger.arm("auto", pending, 30 * day)).toBe("shadow");
		expect(ledger.arm("auto", "new", 30 * day)).toBe("shadow");
		expect(ledger.stats("auto", 30 * day)).toMatchObject({ phase: "shadow", rollbacks: 1, treatment: 0 });
	});

	test("a trial without sufficient evidence expires even if a session is resumed", () => {
		using db = openDatabase(":memory:");
		const ledger = new RewardLedger(db, "bank", "/repo");
		warm(ledger);
		const treatment = assigned(ledger, "treatment", "stale");
		const resumed = new RewardLedger(db, "bank", "/repo");
		expect(resumed.arm("auto", treatment, 30 * day)).toBe("shadow");
		expect(resumed.stats("auto", 30 * day)).toMatchObject({ phase: "shadow", rollbacks: 1 });
	});
});
