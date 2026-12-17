import type { Database } from "bun:sqlite";
import { parseIsoDateTimeUtc } from "../util/datetime";
import { VERACITY_WEIGHTS } from "./veracity-consolidation";

export type BeliefMode = "off" | "shadow" | "active";

export interface BeliefClaim {
	subject: string;
	predicate: string;
	value: string;
	/** State assignments transition; single values need a correction; many coexist.
	 * An unspecified relation is non-exclusive until an explicit conflict identifies it. */
	cardinality?: "state" | "single" | "many";
	condition?: string;
	correction?: boolean;
	sessionOnly?: boolean;
	evidence?: { path: string; digest: string };
}

export interface BeliefObservation extends BeliefClaim {
	authority: "user" | "tool" | "inferred";
	sessionId: string;
	project: string;
	sourceId: string;
}

export interface BeliefCandidate extends BeliefObservation {
	slotKey: string;
	observedAt: number;
	/** Opaque revision for checking a match after asynchronous classification. */
	sourceHash?: string;
}

type Relation = "new" | "confirmation" | "contradiction" | "correction";

export interface BeliefDecision extends BeliefObservation {
	/** Includes scope and condition, and the value for non-exclusive relations. */
	slotKey: string;
	status: "active" | "disputed" | "superseded" | "out-of-scope";
	confidence: number;
	surprise: number;
	supersededBy?: string;
}

/** Status counts are observations, not distinct values. Independent confirmations
 * also count toward their current status; contradictions count prediction errors. */
export interface BeliefStats {
	active: number;
	disputed: number;
	superseded: number;
	confirmations: number;
	contradictions: number;
	maxSurprise: number;
}

function canonical(text: string): string {
	return text.normalize("NFC").trim().replace(/\s+/gu, " ").toLowerCase();
}

function slotOf(claim: BeliefObservation, predicate: string, value: string | [string] | null): string {
	return JSON.stringify([
		claim.project,
		claim.sessionOnly ? claim.sessionId : null,
		canonical(claim.subject),
		predicate,
		canonical(claim.condition ?? ""),
		value,
	]);
}

interface ObservationRow {
	id: number;
	sourceId: string;
	sourceHash: string | null;
	slotKey: string;
	subject: string;
	predicate: string;
	value: string;
	cardinality: BeliefClaim["cardinality"] | null;
	sourceValue: string | null;
	condition: string | null;
	correction: number;
	sessionOnly: number;
	sessionId: string;
	project: string;
	authority: BeliefObservation["authority"];
	evidencePath: string | null;
	evidenceDigest: string | null;
	observedAt: number;
	sourceOrder: number;
	confirmation: number;
	surprise: number;
	replacedBy: string | null;
	retiredConfidence: number | null;
}

interface SourceRow {
	content: string;
	timestamp: string | null;
	sourceOrder: number;
	valid_until: string | null;
	superseded_by: string | null;
}

interface Source {
	hash: string | null;
	time: number;
	order: number;
}

/** Epoch milliseconds of a stored ISO timestamp; 0 when absent or unparseable. */
function timestampMs(value: string | null): number {
	if (!value) return 0;
	try {
		return parseIsoDateTimeUtc(value).getTime();
	} catch {
		return 0;
	}
}

function observationOf(row: ObservationRow): BeliefObservation {
	return {
		sourceId: row.sourceId,
		subject: row.subject,
		predicate: row.predicate,
		value: row.value,
		cardinality: row.cardinality ?? undefined,
		condition: row.condition ?? undefined,
		correction: !!row.correction,
		sessionOnly: !!row.sessionOnly,
		sessionId: row.sessionId,
		project: row.project,
		authority: row.authority,
		evidence:
			row.evidencePath && row.evidenceDigest ? { path: row.evidencePath, digest: row.evidenceDigest } : undefined,
	};
}

function sameScope(row: ObservationRow, input: BeliefObservation): boolean {
	return (
		row.project === input.project &&
		!!row.sessionOnly === !!input.sessionOnly &&
		(!row.sessionOnly || row.sessionId === input.sessionId) &&
		canonical(row.condition ?? "") === canonical(input.condition ?? "")
	);
}

function sameEvidence(row: ObservationRow, input: BeliefObservation): boolean {
	return (
		row.evidencePath === (input.evidence?.path ?? null) && row.evidenceDigest === (input.evidence?.digest ?? null)
	);
}

function reliability(row: ObservationRow): number {
	if (row.authority === "user") return VERACITY_WEIGHTS.stated;
	if (row.authority === "tool" && row.evidenceDigest) return 0.9;
	return VERACITY_WEIGHTS[row.authority];
}

interface Support {
	best: ObservationRow;
	confidence: number;
	independent: Set<string>;
}

function evidenceKey(row: ObservationRow): string {
	// A second reading of the same file revision isn't independent evidence.
	return row.evidenceDigest ? JSON.stringify([row.evidencePath, row.evidenceDigest]) : row.sourceId;
}

function supportFor(rows: readonly ObservationRow[], exclude?: ObservationRow): Map<string, Support> {
	const values = new Map<string, Support>();
	for (const row of rows) {
		if (row === exclude) continue;
		const key = evidenceKey(row);
		const support = values.get(row.value);
		if (!support) {
			values.set(row.value, { best: row, confidence: 0.5 * reliability(row), independent: new Set([key]) });
			continue;
		}
		// Rows are chronological; prefer the newest equally authoritative source.
		const best = support.best;
		const correction = row.authority === "user" ? row.correction : 0;
		const previous = best.authority === "user" ? best.correction : 0;
		if (correction + reliability(row) >= previous + reliability(best)) support.best = row;
		if (support.independent.has(key)) continue;
		support.independent.add(key);
		// Same bounded update as VeracityConsolidator, without mutating consolidated_facts.
		support.confidence += (1 - support.confidence) * reliability(row) * 0.3;
	}
	return values;
}

/** Input is in source chronology, not extraction/arrival order. Surprise alone
 * never grants permission to replace another observation. */
function resolution(rows: readonly ObservationRow[]): ObservationRow | undefined {
	const last = rows.at(-1);
	if (!last) return undefined;
	const userCorrection = rows.findLast(row => row.authority === "user" && row.correction);
	const mutable = last.cardinality === "state";
	if (mutable && last.authority === "user") return last;
	const user = rows.findLast(row => row.authority === "user");
	if (userCorrection) return mutable ? user : userCorrection;
	if (user) return undefined;
	// Tool corrections can revise tool-level state, never user statements. A
	// measured transition without a correction requires comparable snapshots.
	if (
		mutable &&
		last.authority === "tool" &&
		last.evidencePath &&
		rows.every(
			row =>
				row.authority === "tool" &&
				row.evidencePath === last.evidencePath &&
				(row.value === last.value || row.evidenceDigest !== last.evidenceDigest),
		)
	)
		return last;
	const correction = rows.findLast(row => row.authority === "tool" && row.correction);
	if (!correction?.evidenceDigest && rows.some(row => row.authority === "tool" && row.evidenceDigest)) return;
	return correction;
}

/** A reversible overlay. Only source cleanup persists when the ledger is disabled;
 * observations and decisions never modify the underlying memories. */
export class BeliefLedger {
	readonly #db: Database;
	readonly #hasWorkingMemory: boolean;
	readonly bank: string;

	constructor(db: Database, bank: string) {
		this.#db = db;
		this.bank = bank;
		this.#hasWorkingMemory =
			db.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_memory'").get() !== null;
		db.exec(`
			CREATE TABLE IF NOT EXISTS belief_observations (
				id INTEGER PRIMARY KEY, bank TEXT NOT NULL, sourceId TEXT NOT NULL, sourceHash TEXT,
				slotKey TEXT NOT NULL, subject TEXT NOT NULL, predicate TEXT NOT NULL, value TEXT NOT NULL,
				cardinality TEXT, sourceValue TEXT,
				condition TEXT, correction INTEGER NOT NULL, sessionOnly INTEGER NOT NULL,
				sessionId TEXT NOT NULL, project TEXT NOT NULL, authority TEXT NOT NULL,
				evidencePath TEXT, evidenceDigest TEXT, observedAt INTEGER NOT NULL, sourceOrder INTEGER NOT NULL,
				confirmation INTEGER NOT NULL DEFAULT 0, surprise REAL NOT NULL DEFAULT 0,
				replacedBy TEXT, retiredConfidence REAL,
				UNIQUE(bank, sourceId, slotKey, value)
			);
			CREATE INDEX IF NOT EXISTS belief_live_slot ON belief_observations(bank, slotKey, observedAt, sourceOrder)
				WHERE replacedBy IS NULL;
			CREATE INDEX IF NOT EXISTS belief_candidates
				ON belief_observations(bank, project, observedAt DESC, sourceOrder DESC, id DESC)
				WHERE replacedBy IS NULL;
			CREATE TABLE IF NOT EXISTS belief_retired_sources (
				bank TEXT NOT NULL, sourceId TEXT NOT NULL, PRIMARY KEY(bank, sourceId)
			) WITHOUT ROWID;
		`);
		db.transaction(() => {
			// Preserve historical slot identity. The old key encoded exclusivity
			// (null vs a value), not whether a later assignment was a transition.
			if (!db.query("SELECT 1 FROM pragma_table_info('belief_observations') WHERE name = 'cardinality'").get()) {
				db.exec(`
					ALTER TABLE belief_observations ADD COLUMN cardinality TEXT;
					ALTER TABLE belief_observations ADD COLUMN sourceValue TEXT;
					UPDATE belief_observations SET cardinality =
						CASE WHEN json_extract(slotKey, '$[5]') IS NULL THEN 'single' ELSE 'many' END;
				`);
			}
			db.exec(`CREATE INDEX IF NOT EXISTS belief_property
				ON belief_observations(bank, json_set(slotKey, '$[5]', NULL), cardinality)
				WHERE replacedBy IS NULL`);
		}).immediate();
		if (this.#hasWorkingMemory) {
			// A working id is unique across this database. Retire each bank's
			// observations before dropping the text, even on a ledger-free connection.
			const retire = `
				INSERT INTO belief_retired_sources(bank, sourceId)
					SELECT bank, sourceId FROM belief_observations WHERE sourceId = OLD.id
					ON CONFLICT DO NOTHING;
				DELETE FROM belief_observations WHERE sourceId = OLD.id;
			`;
			db.exec(`
				CREATE INDEX IF NOT EXISTS belief_source ON belief_observations(sourceId, bank);
				CREATE TRIGGER IF NOT EXISTS belief_working_delete AFTER DELETE ON working_memory
					BEGIN ${retire} END;
				CREATE TRIGGER IF NOT EXISTS belief_working_edit AFTER UPDATE OF content ON working_memory
					WHEN OLD.content IS NOT NEW.content
					BEGIN ${retire} END;
			`);
		}
	}

	#source(id: string): Source | undefined {
		// A standalone ledger has no BEAM lifecycle; the caller owns forget().
		if (!this.#hasWorkingMemory) return { hash: null, time: Date.now(), order: 0 };
		const raw = this.#db
			.query<SourceRow, [string]>(`
			SELECT content, timestamp, rowid AS sourceOrder, valid_until, superseded_by FROM working_memory WHERE id = ?
		`)
			.get(id);
		if (!raw || raw.superseded_by !== null) return undefined;
		if (raw.valid_until && timestampMs(raw.valid_until) <= Date.now()) return undefined;
		return {
			hash: Bun.SHA256.hash(raw.content, "hex"),
			time: timestampMs(raw.timestamp),
			order: raw.sourceOrder,
		};
	}

	isCurrentSource(sourceId: string, sourceHash: string): boolean {
		return this.#source(sourceId)?.hash === sourceHash && !this.isRetiredSource(sourceId);
	}

	#bySource(id: string): ObservationRow[] {
		return this.#db
			.query<ObservationRow, [string, string]>("SELECT * FROM belief_observations WHERE bank = ? AND sourceId = ?")
			.all(this.bank, id);
	}

	#live(slot: string): ObservationRow[] {
		return this.#db
			.query<ObservationRow, [string, string]>(`
			SELECT * FROM belief_observations WHERE bank = ? AND slotKey = ? AND replacedBy IS NULL
			ORDER BY observedAt, sourceOrder, id
		`)
			.all(this.bank, slot);
	}

	#forget(id: string): void {
		this.#db.query("DELETE FROM belief_observations WHERE bank = ? AND sourceId = ?").run(this.bank, id);
		// Edits may leave delayed extraction rows pointing at the original id.
		this.#db.query("INSERT OR IGNORE INTO belief_retired_sources(bank, sourceId) VALUES (?, ?)").run(this.bank, id);
	}

	forget(sourceId: string): void {
		this.#db.transaction(() => this.#forget(sourceId)).immediate();
	}

	isRetiredSource(sourceId: string): boolean {
		return (
			this.#db
				.query("SELECT 1 FROM belief_retired_sources WHERE bank = ? AND sourceId = ?")
				.get(this.bank, sourceId) !== null
		);
	}

	#reconcile(rows: ObservationRow[], checked: Map<string, Source | undefined>): ObservationRow[] {
		if (!this.#hasWorkingMemory) return rows;
		return rows.filter(row => {
			if (!checked.has(row.sourceId)) checked.set(row.sourceId, this.#source(row.sourceId));
			if (checked.get(row.sourceId)?.hash === row.sourceHash) return true;
			this.#forget(row.sourceId);
			return false;
		});
	}

	/** No global-to-project widening: a semantic link must stay inside its originating scope. */
	candidates(sessionId: string, project: string, excludeSourceId: string, limit: number): BeliefCandidate[] {
		if (!Number.isSafeInteger(limit) || limit <= 0) return [];
		return this.#db
			.transaction(() => {
				const rows = this.#db
					.query<ObservationRow, [string, string, string, string, number]>(`
					SELECT * FROM belief_observations
					WHERE bank = ? AND project = ? AND (sessionOnly = 0 OR sessionId = ?)
						AND sourceId <> ? AND replacedBy IS NULL
					ORDER BY observedAt DESC, sourceOrder DESC, id DESC LIMIT ?
				`)
					.all(this.bank, project, sessionId, excludeSourceId, limit);
				return this.#reconcile(rows, new Map()).map(row => ({
					...observationOf(row),
					slotKey: row.slotKey,
					observedAt: row.observedAt,
					sourceHash: row.sourceHash ?? undefined,
				}));
			})
			.immediate();
	}

	observe(observation: BeliefObservation): void {
		this.#db.transaction(() => this.#observe(observation)).immediate();
	}

	observeSemantic(input: BeliefObservation, sourceHash: string, relation: Relation, prior?: BeliefCandidate): void {
		this.#db
			.transaction(() => {
				const source = this.#source(input.sourceId);
				if (!source || source.hash !== sourceHash || this.isRetiredSource(input.sourceId)) return;
				if (relation === "new") {
					if (!prior) this.#observe({ ...input, correction: false }, source, relation);
					return;
				}
				if (!prior || prior.sourceId === input.sourceId) return;
				// Re-read the referenced vote, not just its slot. A different revision,
				// a changed measurement, or another writer's resolution invalidates it.
				const rows = this.#reconcile(this.#bySource(prior.sourceId), new Map());
				const match = rows.find(
					row =>
						row.replacedBy === null &&
						row.slotKey === prior.slotKey &&
						row.value === prior.value &&
						row.observedAt === prior.observedAt &&
						row.sourceHash === prior.sourceHash &&
						row.subject === prior.subject &&
						row.predicate === prior.predicate &&
						row.sessionId === prior.sessionId &&
						sameScope(row, prior) &&
						row.authority === prior.authority &&
						row.cardinality === (prior.cardinality ?? null) &&
						!!row.correction === !!prior.correction &&
						sameEvidence(row, prior) &&
						sameScope(row, input),
				);
				if (!match) return;
				const correction =
					relation === "correction" &&
					match.cardinality !== "many" &&
					input.cardinality !== "many" &&
					((input.authority === "user" && match.authority !== "user") ||
						source.time > match.observedAt ||
						(source.time === match.observedAt && source.order > match.sourceOrder)) &&
					(input.authority === "user" ||
						(input.authority === "tool" && input.correction && match.authority !== "user"));
				this.#observe({ ...input, correction }, source, relation, match);
			})
			.immediate();
	}

	/** An untyped value starts in its own slot, distinct from an explicit
	 * collection member. Once identified, the original key stays stable across
	 * corrections and paraphrases, including references held by other writers. */
	#directSlot(
		input: BeliefObservation,
		predicate: string,
		value: string,
		checked: Map<string, Source | undefined>,
	): { slot: string; cardinality?: BeliefClaim["cardinality"]; promote?: boolean } {
		if (input.cardinality === "many") return { slot: slotOf(input, predicate, value), cardinality: "many" };
		const property = slotOf(input, predicate, null);
		const correction = input.correction && input.authority !== "inferred";
		const rows = this.#db
			.query<ObservationRow, [string, string, number, string | null]>(`
			SELECT * FROM belief_observations WHERE bank = ? AND json_set(slotKey, '$[5]', NULL) = ?
				AND replacedBy IS NULL AND (cardinality IN ('state', 'single')
					OR (? AND cardinality IS NULL) OR (cardinality = 'many' AND value = ?))
		`)
			.all(this.bank, property, Number(!!correction), input.cardinality ? null : value);
		const live = this.#reconcile(rows, checked);
		const member = live.find(row => row.cardinality === "many");
		if (member) return { slot: member.slotKey, cardinality: "many" };
		const established = live.find(row => row.cardinality && row.value === value) ?? live.find(row => row.cardinality);
		const cardinality = input.cardinality ?? "single";
		if (established) {
			if (established.value === value || live.every(row => !row.cardinality || row.slotKey === established.slotKey))
				return { slot: established.slotKey, cardinality };
			// Several independently identified slots share a name. A name alone
			// cannot select which one is changing.
			return { slot: slotOf(input, predicate, [value]) };
		}
		const anchor = live[0]?.slotKey;
		if (correction && live.every(row => row.slotKey === anchor)) {
			// No candidate index: a correction can identify at most one old value.
			return { slot: anchor ?? property, cardinality, promote: !!anchor };
		}
		if (input.cardinality) return { slot: property, cardinality };
		return { slot: slotOf(input, predicate, [value]) };
	}

	#observe(
		input: BeliefObservation,
		source = this.#source(input.sourceId),
		relation?: Relation,
		match?: ObservationRow,
	): void {
		const { sourceId, authority, evidence } = input;
		const predicate = canonical(input.predicate).replace(/[ -]+/gu, "_");
		const subject = input.subject.trim();
		const sourceValue = input.value.normalize("NFC").trim();
		if (!sourceId || !predicate || !subject || !sourceValue || (input.sessionOnly && !input.sessionId)) return;
		const checked = new Map([[sourceId, source]]);
		const existing = this.#reconcile(this.#bySource(sourceId), checked);
		if (!source || (authority === "inferred" && this.isRetiredSource(sourceId))) return;
		const original = existing.find(
			row =>
				(row.sourceValue ?? row.value) === sourceValue &&
				row.predicate === predicate &&
				canonical(row.subject) === canonical(subject) &&
				sameScope(row, input),
		);
		if (relation && original) {
			if (
				original.replacedBy ||
				(original.authority !== "inferred" && original.authority !== authority) ||
				!sameEvidence(original, input)
			)
				return;
			if (original.cardinality === "many" && match?.cardinality !== "many") return;
		}
		if (relation && authority === "tool" && input.correction && !evidence && !original?.correction) return;

		let value = sourceValue;
		let cardinality = input.cardinality;
		let slot: string;
		let promote = false;
		if (match && relation === "confirmation") {
			// Different wording can confirm the same value. Keep the source's own
			// spelling for idempotence when deterministic extraction runs again.
			value = match.value;
			slot = match.slotKey;
			cardinality = match.cardinality === "state" ? "single" : (match.cardinality ?? undefined);
		} else if (match && (match.cardinality === "many" || cardinality === "many")) {
			cardinality = "many";
			slot = slotOf(input, predicate, value);
		} else if (match) {
			if (value === match.value) return;
			// A contradiction isn't a state transition, even if the model calls
			// the new field mutable. Only a correction can resolve this conflict.
			cardinality = "single";
			slot = match.slotKey;
			promote = !match.cardinality;
		} else if (original && original.sourceValue !== null) {
			// A deterministic replay of an already bound paraphrase is not a new slot.
			slot = original.slotKey;
			value = original.value;
			cardinality = original.cardinality ?? undefined;
		} else {
			const direct = this.#directSlot(input, predicate, value, checked);
			slot = direct.slot;
			cardinality = direct.cardinality;
			promote = !!direct.promote;
			// A "new" classification has no permission to resolve an existing slot.
			if (relation === "new" && this.#reconcile(this.#live(slot), checked).some(row => row.id !== original?.id))
				return;
		}
		if (
			match &&
			existing.some(row => row !== original && row.slotKey === slot && row.value !== value && !row.replacedBy)
		)
			return;
		if (
			authority === "inferred" &&
			existing.some(
				row =>
					row.authority !== "inferred" &&
					(row.slotKey === slot || row.project !== input.project || row.sessionOnly || row.condition),
			)
		)
			return;
		// A structural claim may have been recorded before its paraphrase was
		// matched. Move that vote, never duplicate it or strand earlier replacements.
		if (original && (original.slotKey !== slot || original.value !== value)) {
			if (
				(!match && !(original.authority === "inferred" && authority !== "inferred")) ||
				this.#db
					.query("SELECT 1 FROM belief_observations WHERE bank = ? AND slotKey = ? AND replacedBy = ?")
					.get(this.bank, original.slotKey, sourceId)
			)
				return;
			this.#db.query("DELETE FROM belief_observations WHERE id = ?").run(original.id);
		}
		if (promote) {
			this.#db
				.query(`UPDATE belief_observations SET cardinality = 'single'
					WHERE bank = ? AND slotKey = ? AND cardinality IS NULL AND replacedBy IS NULL`)
				.run(this.bank, slot);
		}
		const prior = existing.find(row => row.slotKey === slot && row.value === value);
		if (prior) {
			const upgrade =
				(authority !== "inferred" && prior.authority === "inferred") ||
				(authority === "user" && prior.authority === "tool") ||
				(authority === prior.authority && authority !== "inferred" && input.correction && !prior.correction);
			// BEAM can reuse a source id for a user repeating a previous correction.
			const reversal =
				authority === "user" &&
				input.correction &&
				prior.replacedBy &&
				source.hash &&
				source.time > prior.observedAt;
			if (!upgrade && !reversal) {
				// BEAM deduplicates identical prose even when the backing file
				// changed. Refresh the measurement, not the vote or its chronology.
				if (evidence && authority !== "inferred" && authority === prior.authority && !sameEvidence(prior, input)) {
					this.#db
						.query("UPDATE belief_observations SET evidencePath = ?, evidenceDigest = ? WHERE id = ?")
						.run(evidence.path, evidence.digest, prior.id);
				}
				return;
			}
			this.#db.query("DELETE FROM belief_observations WHERE id = ?").run(prior.id);
		}
		this.#db
			.query(`
			INSERT INTO belief_observations(bank, sourceId, sourceHash, slotKey, subject, predicate, value,
				cardinality, sourceValue, condition, correction, sessionOnly, sessionId, project, authority,
				evidencePath, evidenceDigest, observedAt, sourceOrder)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		`)
			.run(
				this.bank,
				sourceId,
				source.hash,
				slot,
				subject,
				predicate,
				value,
				cardinality ?? null,
				match || original?.sourceValue ? sourceValue : null,
				input.condition?.trim() || null,
				Number(!!input.correction),
				Number(!!input.sessionOnly),
				input.sessionId,
				input.project,
				authority,
				evidence?.path ?? null,
				evidence?.digest ?? null,
				source.time,
				source.order,
			);
		const live = this.#reconcile(this.#live(slot), checked);
		if (live.length === 1) return;
		const added = live.find(row => row.sourceId === sourceId && row.value === value);
		if (!added) throw new Error("Belief observation missing inside transaction");
		const before = supportFor(live, added);
		const same = before.get(value);
		const confirmation = same !== undefined && !same.independent.has(evidenceKey(added));
		let priorConfidence = 0;
		for (const [other, support] of before) {
			if (other !== value) priorConfidence = Math.max(priorConfidence, support.confidence);
		}
		// Disjoint conditions and non-exclusive values have separate slots. Inside
		// one slot, incompatible assignments conflict fully; agreement costs zero.
		const conflictStrength = same && !(authority === "user" && input.correction) ? 0 : 1;
		const surprise = priorConfidence * conflictStrength * reliability(added);
		this.#db
			.query("UPDATE belief_observations SET confirmation = ?, surprise = ? WHERE id = ?")
			.run(Number(confirmation), surprise, added.id);
		if (!priorConfidence) return;
		const winner = resolution(live);
		if (!winner) return;
		const support = supportFor(live);
		for (const row of live) {
			if (row.value === winner.value) continue;
			this.#db
				.query("UPDATE belief_observations SET replacedBy = ?, retiredConfidence = ? WHERE id = ?")
				.run(winner.sourceId, support.get(row.value)?.confidence ?? 0, row.id);
		}
	}

	decisions(sourceIds: readonly string[], sessionId: string, project: string): Map<string, BeliefDecision[]> {
		const result = new Map<string, BeliefDecision[]>();
		if (!sourceIds.length) return result;
		this.#db
			.transaction(() => {
				const checked = new Map<string, Source | undefined>();
				const slots = new Map<string, Map<string, Support>>();
				for (const id of new Set(sourceIds)) {
					const rows = this.#reconcile(this.#bySource(id), checked);
					if (!rows.length) continue;
					const decisions: BeliefDecision[] = [];
					for (const row of rows) {
						let values = slots.get(row.slotKey);
						if (!values) {
							values = supportFor(this.#reconcile(this.#live(row.slotKey), checked));
							slots.set(row.slotKey, values);
						}
						const outside =
							(row.project !== "" && row.project !== project) ||
							(row.sessionOnly && row.sessionId !== sessionId);
						const status = outside
							? "out-of-scope"
							: row.replacedBy !== null
								? "superseded"
								: values.size > 1
									? "disputed"
									: "active";
						// Follow replacements directly to the current winner. Removing a winner
						// never reactivates earlier retired values or emits a dangling id.
						const winner =
							status === "superseded" && values.size === 1 ? values.values().next().value?.best : undefined;
						decisions.push({
							...observationOf(row),
							slotKey: row.slotKey,
							status,
							surprise: row.surprise,
							supersededBy: winner?.sourceId,
							confidence: row.retiredConfidence ?? values.get(row.value)?.confidence ?? 0,
						});
					}
					result.set(id, decisions);
				}
			})
			.immediate();
		return result;
	}

	stats(): BeliefStats {
		return this.#db
			.transaction(() => {
				const all = this.#db
					.query<ObservationRow, [string]>("SELECT * FROM belief_observations WHERE bank = ?")
					.all(this.bank);
				const rows = this.#reconcile(all, new Map());
				const values = new Map<string, string>();
				const disputed = new Set<string>();
				for (const row of rows) {
					if (row.replacedBy !== null) continue;
					if (values.has(row.slotKey) && values.get(row.slotKey) !== row.value) disputed.add(row.slotKey);
					values.set(row.slotKey, row.value);
				}
				const stats: BeliefStats = {
					active: 0,
					disputed: 0,
					superseded: 0,
					confirmations: 0,
					contradictions: 0,
					maxSurprise: 0,
				};
				for (const row of rows) {
					if (row.replacedBy !== null) stats.superseded++;
					else if (disputed.has(row.slotKey)) stats.disputed++;
					else stats.active++;
					stats.confirmations += row.confirmation;
					if (row.surprise > 0) stats.contradictions++;
					stats.maxSurprise = Math.max(stats.maxSurprise, row.surprise);
				}
				return stats;
			})
			.immediate();
	}
}
