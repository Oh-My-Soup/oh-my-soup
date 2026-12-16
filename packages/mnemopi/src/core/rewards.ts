import type { Database } from "bun:sqlite";
import { normalizePathForComparison } from "@oh-my-soup/pi-utils/dirs";

export type RewardMode = "off" | "shadow" | "auto";
export type RewardKind = "memory" | "tool" | "strategy";
export type RewardArm = "shadow" | "control" | "treatment";

export interface RewardTarget {
	kind: RewardKind;
	key: string;
}

export interface RewardPrediction extends RewardTarget {
	expected: number;
	/** Confidence in this target's attribution, independent of the check itself. */
	weight?: number;
}

export interface RewardStats {
	phase: "shadow" | "trial" | "active";
	outcomes: number;
	memoryOutcomes: number;
	eligibleMemoryOutcomes: number;
	byKind: { kind: string; outcomes: number; successes: number }[];
	successes: number;
	lastError: number | null;
	proposed: number;
	applied: number;
	control: number;
	controlWins: number;
	treatment: number;
	treatmentWins: number;
	rollbacks: number;
	estimates: Array<RewardPrediction & { samples: number }>;
}

type Policy = Pick<RewardStats, "phase" | "proposed" | "applied" | "rollbacks"> & { started: number };
type Totals = Pick<RewardStats, "outcomes" | "memoryOutcomes" | "eligibleMemoryOutcomes" | "successes" | "lastError">;
interface Score {
	expected: number;
	updated: number;
}
interface Sample {
	count: number;
	wins: number;
	recentWins: number;
}

const MONTH = 30 * 24 * 60 * 60 * 1000;
const HISTORY = 2048;
const MIN_ARM = 20;
const RECENT = 8;
const MIN_CONFIDENCE = 0.75;
const EVIDENCE_KINDS = ["test", "build", "typecheck", "diagnostics"] as const;
export interface RewardEvidence {
	kind: (typeof EVIDENCE_KINDS)[number];
	weight: number;
	eligible: boolean;
}
const STRICT_TEST: RewardEvidence = { kind: "test", weight: 1, eligible: true };

// The only readable keys on disk are a fixed tool/strategy vocabulary, never file extensions from the caller.
function validTarget({ kind, key }: RewardTarget): boolean {
	switch (kind) {
		case "memory":
			return /^[a-f0-9]{64}$/.test(key);
		case "tool":
			return /^(edit|write|ast_edit|task):(ts|js|py|rs)$/.test(key);
		case "strategy":
			return /^(direct|repair|baseline-first|delegated):(ts|js|py|rs)$/.test(key);
		default:
			return false;
	}
}

function decayed(score: Score | null, now: number): number {
	if (!score) return 0.5;
	return 0.5 + (score.expected - 0.5) * 2 ** (-Math.max(0, now - score.updated) / MONTH);
}

// Require separated 95% Wilson intervals as well as a practically meaningful lead.
function wilson({ count, wins }: Sample, side: -1 | 1): number {
	const z = 1.96;
	const p = wins / count;
	const radius = z * Math.sqrt(count * p * (1 - p) + (z * z) / 4);
	return (wins + (z * z) / 2 + side * radius) / (count + z * z);
}

/** Verified attempts train estimates. Only randomized, delivered pair outcomes evaluate ranking. */
export class RewardLedger {
	readonly #db: Database;
	readonly #scope: string;

	constructor(db: Database, bank: string, project: string) {
		this.#db = db;
		this.#scope = Bun.SHA256.hash(JSON.stringify([bank, normalizePathForComparison(project)]), "hex");
		db.transaction(() => {
			db.exec(`
			CREATE TABLE IF NOT EXISTS reward_policy (
				scope TEXT PRIMARY KEY, phase TEXT NOT NULL DEFAULT 'shadow', started INTEGER NOT NULL DEFAULT 0,
				proposed INTEGER NOT NULL DEFAULT 0, applied INTEGER NOT NULL DEFAULT 0, rollbacks INTEGER NOT NULL DEFAULT 0
			);
			CREATE TABLE IF NOT EXISTS reward_scores (
				scope TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
				expected REAL NOT NULL, updated INTEGER NOT NULL, samples INTEGER NOT NULL,
				PRIMARY KEY(scope, kind, key)
			);
			CREATE INDEX IF NOT EXISTS reward_updated ON reward_scores(scope, updated);
			CREATE TABLE IF NOT EXISTS reward_assignments (
				scope TEXT NOT NULL, session TEXT NOT NULL, epoch INTEGER NOT NULL, arm TEXT NOT NULL,
				sampled INTEGER NOT NULL DEFAULT 0,
				PRIMARY KEY(scope, session)
			);
			CREATE INDEX IF NOT EXISTS reward_assigned ON reward_assignments(scope);
			CREATE TABLE IF NOT EXISTS reward_outcomes (
				id INTEGER PRIMARY KEY, scope TEXT NOT NULL, attempt TEXT NOT NULL, session TEXT NOT NULL,
				epoch INTEGER NOT NULL, arm TEXT NOT NULL, observed INTEGER NOT NULL,
				linked INTEGER NOT NULL, passed INTEGER NOT NULL, error REAL NOT NULL,
				kind TEXT NOT NULL DEFAULT 'test', weight REAL NOT NULL DEFAULT 1, eligible INTEGER NOT NULL DEFAULT 1,
				UNIQUE(scope, attempt)
			);
			CREATE INDEX IF NOT EXISTS reward_history ON reward_outcomes(scope);
			CREATE INDEX IF NOT EXISTS reward_comparison ON reward_outcomes(scope, epoch, arm);
			CREATE UNIQUE INDEX IF NOT EXISTS reward_first ON reward_outcomes(scope, session) WHERE arm != 'shadow';
			`);
			// Older ledgers contained only strict tests. Keep their history and dedup keys intact.
			if (!db.query("SELECT 1 FROM pragma_table_info('reward_outcomes') WHERE name = 'kind'").get()) {
				db.exec(`
					ALTER TABLE reward_outcomes ADD COLUMN kind TEXT NOT NULL DEFAULT 'test';
					ALTER TABLE reward_outcomes ADD COLUMN weight REAL NOT NULL DEFAULT 1;
					ALTER TABLE reward_outcomes ADD COLUMN eligible INTEGER NOT NULL DEFAULT 1;
				`);
			}
			db.query("INSERT OR IGNORE INTO reward_policy(scope) VALUES (?)").run(this.#scope);
		}).immediate();
	}

	#expected(target: RewardTarget, now: number): number {
		const row = this.#db
			.query<Score, [string, string, string]>(
				"SELECT expected, updated FROM reward_scores WHERE scope = ? AND kind = ? AND key = ?",
			)
			.get(this.#scope, target.kind, target.key);
		return decayed(row, now);
	}

	predict(targets: readonly RewardTarget[], now = Date.now()): RewardPrediction[] {
		return targets.map(target => ({ ...target, expected: this.#expected(target, now) }));
	}

	// A shared bank can have scores for this exact bank/id/content digest in several projects.
	// Deleting the memory must remove them even if learning is now off, without initializing a ledger.
	static forget(db: Database, memoryKey: string): void {
		if (!db.query("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'reward_scores'").get()) return;
		db.query("DELETE FROM reward_scores WHERE kind = 'memory' AND key = ?").run(memoryKey);
	}

	forget(memoryKey: string): void {
		RewardLedger.forget(this.#db, memoryKey);
	}

	#policy(): Policy {
		return this.#db
			.query<Policy, [string]>(
				"SELECT phase, started, proposed, applied, rollbacks FROM reward_policy WHERE scope = ?",
			)
			.get(this.#scope)!;
	}

	#sample(arm: RewardArm, epoch: number, now: number): Sample {
		const rows = this.#db
			.query<{ passed: number }, [string, number, string, number]>(`
				SELECT passed FROM reward_outcomes WHERE scope = ? AND epoch = ? AND arm = ? AND observed > ?
				AND linked = 1 AND eligible = 1
				ORDER BY id DESC LIMIT 64`)
			.all(this.#scope, epoch, arm, now - MONTH);
		let wins = 0;
		let recentWins = 0;
		for (let i = 0; i < rows.length; i++) {
			wins += rows[i].passed;
			if (i < RECENT) recentWins += rows[i].passed;
		}
		return { count: rows.length, wins, recentWins };
	}

	// Rollbacks double as epoch boundaries: neither old shadow warmup nor old trial results can reopen a trial.
	#evaluate(policy: Policy, now: number, newSample = false): void {
		if (policy.phase === "shadow") return;
		const t = this.#sample("treatment", policy.rollbacks, now);
		const c = this.#sample("control", policy.rollbacks, now);
		const paired = Math.min(t.count, c.count);
		const stale = policy.phase === "trial" ? now - policy.started >= MONTH : paired < MIN_ARM;
		if (stale || (paired >= RECENT && t.recentWins < c.recentWins)) {
			policy.phase = "shadow";
			policy.rollbacks++;
		} else if (
			newSample &&
			policy.phase === "trial" &&
			paired >= MIN_ARM &&
			t.wins / t.count - c.wins / c.count >= 0.1 &&
			wilson(t, -1) > wilson(c, 1)
		) {
			policy.phase = "active";
		} else {
			return;
		}
		this.#db
			.query("UPDATE reward_policy SET phase = ?, rollbacks = ? WHERE scope = ?")
			.run(policy.phase, policy.rollbacks, this.#scope);
	}

	#session(sessionId: string): string {
		return Bun.SHA256.hash(`${this.#scope}:${sessionId}`, "hex");
	}

	arm(mode: RewardMode, sessionId: string, now = Date.now()): RewardArm {
		if (mode !== "auto" || !sessionId) return "shadow";
		const session = this.#session(sessionId);
		return this.#db
			.transaction((): RewardArm => {
				const policy = this.#policy();
				this.#evaluate(policy, now);
				const existing = this.#db
					.query<{ epoch: number; arm: RewardArm }, [string, string]>(
						"SELECT epoch, arm FROM reward_assignments WHERE scope = ? AND session = ?",
					)
					.get(this.#scope, session);
				if (existing) return existing.epoch === policy.rollbacks ? existing.arm : "shadow";

				if (policy.phase === "shadow") {
					const ready = this.#db
						.query(`SELECT COUNT(*) FROM reward_outcomes
							WHERE scope = ? AND epoch = ? AND linked = 1 AND eligible = 1 AND observed > ?
							HAVING COUNT(*) >= 12 AND COUNT(DISTINCT session) >= 4`)
						.get(this.#scope, policy.rollbacks, now - MONTH);
					if (ready) {
						policy.phase = "trial";
						this.#db
							.query("UPDATE reward_policy SET phase = 'trial', started = ? WHERE scope = ?")
							.run(now, this.#scope);
					}
				}
				// Persist the original bucket assignment across promotion and process restarts.
				const threshold = policy.phase === "active" ? 12 : policy.phase === "trial" ? 4 : 0;
				const arm =
					threshold === 0 ? "shadow" : Number.parseInt(session[0], 16) < threshold ? "treatment" : "control";
				this.#db
					.query("INSERT INTO reward_assignments(scope, session, epoch, arm) VALUES (?, ?, ?, ?)")
					.run(this.#scope, session, policy.rollbacks, arm);
				this.#db
					.query(`DELETE FROM reward_assignments WHERE scope = ? AND rowid <= (
						SELECT rowid FROM reward_assignments WHERE scope = ? ORDER BY rowid DESC LIMIT 1 OFFSET ?)`)
					.run(this.#scope, this.#scope, HISTORY);
				return arm;
			})
			.immediate();
	}

	exposure(arm: RewardArm): void {
		this.#db
			.query("UPDATE reward_policy SET proposed = proposed + 1, applied = applied + ? WHERE scope = ?")
			.run(Number(arm === "treatment"), this.#scope);
	}

	settle(
		attempt: string,
		predictions: readonly RewardPrediction[],
		passed: boolean,
		arm: RewardArm,
		sessionId: string,
		now = Date.now(),
		evidence: RewardEvidence = STRICT_TEST,
	): boolean {
		if (!attempt || !sessionId || !predictions.length) return false;
		const { kind, weight } = evidence;
		if (!EVIDENCE_KINDS.includes(kind) || !Number.isFinite(weight) || weight <= 0 || weight > 1) return false;
		const actual = Number(passed);
		let linked = false;
		let eligible = kind === "test" && evidence.eligible === true && weight >= MIN_CONFIDENCE;
		let error = 0;
		for (const prediction of predictions) {
			const confidence = prediction.weight ?? 1;
			if (!validTarget(prediction) || !(prediction.expected >= 0 && prediction.expected <= 1)) return false;
			if (!Number.isFinite(confidence) || confidence <= 0 || confidence > 1) return false;
			if (prediction.kind === "memory") {
				linked = true;
				// Strong tests with a weak semantic link still train scores, never the ranking trial.
				if (weight * confidence < MIN_CONFIDENCE) eligible = false;
			}
			error += actual - prediction.expected;
		}
		const session = this.#session(sessionId);
		const digest = Bun.SHA256.hash(`${this.#scope}:${attempt}`, "hex");
		return this.#db
			.transaction(() => {
				const policy = this.#policy();
				let credited: RewardArm = "shadow";
				if (linked && eligible && arm !== "shadow") {
					this.#evaluate(policy, now);
					const assigned = this.#db
						.query(`SELECT 1 FROM reward_assignments
							WHERE scope = ? AND session = ? AND epoch = ? AND arm = ? AND sampled = 0
							AND NOT EXISTS (SELECT 1 FROM reward_outcomes WHERE scope = ? AND session = ? AND arm != 'shadow')`)
						.get(this.#scope, session, policy.rollbacks, arm, this.#scope, session);
					if (assigned) credited = arm;
					// A result delivered after rollback cannot warm the next trial.
					if (policy.phase === "shadow") eligible = false;
				}
				const inserted = this.#db
					.query(`INSERT INTO reward_outcomes(
							scope, attempt, session, epoch, arm, observed, linked, passed, error, kind, weight, eligible)
						VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(scope, attempt) DO NOTHING`)
					.run(
						this.#scope,
						digest,
						session,
						policy.rollbacks,
						credited,
						now,
						Number(linked),
						actual,
						error / predictions.length,
						kind,
						weight,
						Number(eligible),
					);
				if (!inserted.changes) return false;

				// A concurrent settlement can change the estimate, but never the pre-test prediction error.
				const update = this.#db.query(`INSERT INTO reward_scores(scope, kind, key, expected, updated, samples)
					VALUES (?, ?, ?, ?, ?, 1) ON CONFLICT(scope, kind, key) DO UPDATE SET
					expected = excluded.expected, updated = excluded.updated, samples = samples + 1`);
				for (const prediction of predictions) {
					const rate = 0.2 * weight * (prediction.weight ?? 1);
					const value = this.#expected(prediction, now) + rate * (actual - prediction.expected);
					update.run(this.#scope, prediction.kind, prediction.key, Math.max(0, Math.min(1, value)), now);
				}
				this.#db
					.query(`DELETE FROM reward_outcomes WHERE scope = ? AND id <= (
						SELECT id FROM reward_outcomes WHERE scope = ? ORDER BY id DESC LIMIT 1 OFFSET ?)`)
					.run(this.#scope, this.#scope, HISTORY);
				this.#db
					.query(`DELETE FROM reward_scores WHERE rowid IN (
						SELECT rowid FROM reward_scores WHERE scope = ? ORDER BY updated DESC, rowid DESC LIMIT -1 OFFSET 512)`)
					.run(this.#scope);
				if (credited !== "shadow") {
					// A long session can outlive its first result in the bounded attempt history.
					this.#db
						.query("UPDATE reward_assignments SET sampled = 1 WHERE scope = ? AND session = ?")
						.run(this.#scope, session);
					this.#evaluate(policy, now, true);
				}
				return true;
			})
			.immediate();
	}

	stats(mode: RewardMode, now = Date.now()): RewardStats {
		return this.#db
			.transaction((): RewardStats => {
				const policy = this.#policy();
				if (mode === "auto") this.#evaluate(policy, now);
				const control = this.#sample("control", policy.rollbacks, now);
				const treatment = this.#sample("treatment", policy.rollbacks, now);
				const totals = this.#db
					.query<
						Totals,
						[string, string]
					>(`SELECT COUNT(*) AS outcomes, COALESCE(SUM(linked), 0) AS memoryOutcomes,
						COALESCE(SUM(linked * eligible), 0) AS eligibleMemoryOutcomes,
						COALESCE(SUM(passed), 0) AS successes,
						(SELECT error FROM reward_outcomes WHERE scope = ? ORDER BY id DESC LIMIT 1) AS lastError
						FROM reward_outcomes WHERE scope = ?`)
					.get(this.#scope, this.#scope)!;
				const byKind = this.#db
					.query<RewardStats["byKind"][number], [string]>(`
						SELECT kind, COUNT(*) AS outcomes, SUM(passed) AS successes
						FROM reward_outcomes WHERE scope = ? GROUP BY kind ORDER BY kind`)
					.all(this.#scope);
				const estimates = this.#db
					.query<RewardTarget & Score & { samples: number }, [string]>(`
						SELECT kind, key, expected, updated, samples FROM reward_scores WHERE scope = ? AND kind != 'memory'
						ORDER BY samples DESC, kind, key LIMIT 8`)
					.all(this.#scope)
					.map(row => ({ kind: row.kind, key: row.key, expected: decayed(row, now), samples: row.samples }));
				return {
					...totals,
					byKind,
					phase: mode === "auto" ? policy.phase : "shadow",
					proposed: policy.proposed,
					applied: policy.applied,
					rollbacks: policy.rollbacks,
					control: control.count,
					controlWins: control.wins,
					treatment: treatment.count,
					treatmentWins: treatment.wins,
					estimates,
				};
			})
			.immediate();
	}
}
