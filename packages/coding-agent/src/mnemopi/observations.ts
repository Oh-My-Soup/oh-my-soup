import type { Database } from "bun:sqlite";
import * as path from "node:path";
import type { BeliefClaim, BeliefLedger, BeliefObservation } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { getLanguageFromPath } from "@oh-my-soup/pi-tui/lang-from-path";
import { isRecord } from "@oh-my-soup/pi-utils";
import { redactMemorySecrets } from "../memory-backend/redact";
import type { MnemopiRememberInput, MnemopiRememberOptions } from "./state";

function structuredClaim(raw: unknown): BeliefClaim | undefined {
	if (!isRecord(raw)) return;
	const { subject, predicate, value, cardinality, condition, correction, sessionOnly, evidence } = raw;
	if (typeof subject !== "string" || typeof predicate !== "string" || typeof value !== "string") return;
	if (!subject.trim() || !predicate.trim() || !value.trim()) return;
	const claim: BeliefClaim = { subject, predicate, value };
	if (cardinality !== undefined) {
		if (cardinality !== "state" && cardinality !== "single" && cardinality !== "many") return;
		claim.cardinality = cardinality;
	}
	if (condition !== undefined) {
		if (typeof condition !== "string" || !condition.trim()) return;
		claim.condition = condition;
	}
	if (sessionOnly !== undefined) {
		if (typeof sessionOnly !== "boolean") return;
		claim.sessionOnly = sessionOnly;
	}
	if (correction !== undefined) {
		if (typeof correction !== "boolean") return;
		claim.correction = correction;
	}
	if (evidence !== undefined) {
		if (!isRecord(evidence) || typeof evidence.path !== "string" || !evidence.path.trim()) return;
		if (typeof evidence.digest !== "string" || !/^[0-9a-f]{64}$/i.test(evidence.digest)) return;
		claim.evidence = { path: evidence.path, digest: evidence.digest };
	}
	return claim;
}

// A turn containing examples, reported speech or speculation is not a stream of
// independent assertions. In particular, don't mine assignments inside code blocks.
const QUOTED_OR_QUESTION = /[?`"“”]|(?:^|\s)['‘>]|~~~|\be\.g\.|\bexamples?\b/i;
const UNCERTAIN =
	/\b(?:suppose|imagine|hypothetically|maybe|possibly|probably|might|could|should|would|perhaps|think|guess|unsure|if|unless)\b/i;
const NON_CURRENT = /\b(?:until|except|yesterday|tomorrow|today|previously|used to|last (?:week|month|year))\b/i;
const NON_AUTHOR = /(?:^|[-_:])(?:assistant|system|llm|summary|consolidation)(?:$|[-_:])/i;
const TEMPORARY =
	/\b(?:for (?:(?:this|the current) (?:session|run|task|turn)(?: only)?|now)|this (?:session|run|task|turn) only|temporarily|just this once)\b/i;
const CORRECTION =
	/^(?:correction|actually|(?:i|we) (?:was|were) wrong|(?:the |my |our )?assumption (?:was wrong|failed))[:,! .-]+/i;
const FAILED_ASSUMPTION = /^(?:i|we) (?:thought|assumed|expected) .+?[,;.]?\s+but\s+/i;

function nonAssertion(text: string): boolean {
	return QUOTED_OR_QUESTION.test(text) || UNCERTAIN.test(text) || NON_CURRENT.test(text);
}

/** Accept complete user turns only. Never substitute a mixed transcript for absent extractText. */
export function* turns(text: string, transcript: boolean, expectedCount?: number): Generator<string> {
	if (!/^\[role:/im.test(text)) {
		if (!transcript && !/^\s*(?:assistant|system|tool|user):/im.test(text)) yield text;
		return;
	}
	if (!transcript) return;
	// Reject broken framing as a unit. A role marker inside an assistant
	// response must not be interpreted as the start of another user turn.
	const parts = text.split(/^\[role: /m);
	if (parts[0] || (expectedCount !== undefined && parts.length !== expectedCount + 1)) return;
	const users: string[] = [];
	for (let i = 1; i < parts.length; i++) {
		const frame = /^(user|assistant)\]\r?\n([\s\S]*?)\r?\n\[\1:end\]\s*$/.exec(parts[i]);
		if (!frame || /^\[(?:user|assistant):end\]/m.test(frame[2])) return;
		if (frame[1] === "user") users.push(frame[2]);
	}
	yield* users;
}

function preference(topic: string, value: string): BeliefClaim {
	const predicate = `preferred_${topic.toLowerCase().replaceAll(" ", "_")}`;
	return { subject: "user", predicate, value, cardinality: "single" };
}

// Restrict imperative subjects to a named setting, not a pronoun, an
// alternative, a policy clause or a sentence fragment ("enable X and Y").
const AMBIGUOUS_SETTING =
	/\b(?:it|that|this|them|all|and|or|but|not|never|only|to|for|in|by|when|while|after|before|then|again|now|later)\b/i;

function settingCommand(text: string, correction: boolean): BeliefClaim | undefined {
	const toggle = /^(enable|disable|turn on|turn off) (?:the )?([a-z][\w.-]*(?: [a-z][\w.-]*){0,2})$/i.exec(text);
	if (toggle) {
		const [, action, subject] = toggle;
		if (AMBIGUOUS_SETTING.test(subject)) return;
		const enabled = /^(?:enable|turn on)$/i.test(action);
		// Resolve file-extension aliases only for format labels. Unrelated
		// feature names that happen to be extensions must remain distinct.
		const format = /^(?:render ([\w-]+)|([\w-]+) rendering)$/i.exec(subject);
		const language = format && getLanguageFromPath(format[1] ?? format[2]);
		return {
			subject: language ? `${language} rendering` : subject,
			predicate: "enabled",
			value: String(enabled),
			cardinality: "state",
		};
	}
	const set = /^set (?:the )?([a-z][\w.-]*(?: [a-z][\w.-]*)?) to (.+)$/i.exec(text);
	const command =
		set ??
		/^(?:make|set) (?:the )?([a-z][\w.-]*(?: [a-z][\w.-]*)?) (\d.*)$/i.exec(text) ??
		/^(?:the )?([a-z][\w.-]*(?: [a-z][\w.-]*)?)(?: is now | *[:=] *)(\d.+)$/i.exec(text);
	if (!command || AMBIGUOUS_SETTING.test(command[1])) return;
	const [, name, raw] = command;
	const duration =
		/^\d+(?:\.\d+)? *(?:ms|milliseconds?|s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?)$/i.test(raw);
	if (!duration) {
		if (set ? !/^(?!not\b)[\w./+-]+$/i.test(raw) : !correction || !/^\d+(?:\.\d+)?$/.test(raw)) return;
	}
	if (/^(?:true|false|enabled|disabled|on|off)$/i.test(raw)) {
		const enabled = /^(?:true|enabled|on)$/i.test(raw);
		return { subject: name, predicate: "enabled", value: String(enabled), cardinality: "state" };
	}
	// Match the same slots as FIELD=..., SERVICE_FIELD=... and "service field: ...".
	const field = /^([a-z][\w.-]*?)[ ._-]([a-z][\w-]*)$/i.exec(name);
	return { subject: field?.[1] ?? name, predicate: field?.[2] ?? "value", value: raw, cardinality: "state" };
}

/** Parse explicit syntax only. A noun's spelling never decides whether it identifies a release or a unique slot. */
function assertion(text: string, correction = false): BeliefClaim | undefined {
	const command = settingCommand(text, correction);
	if (command) return command;
	const preferred =
		/^(?:my|the user's|user's) preferred ([a-z][\w-]*(?: [\w-]+)*) is (?:now )?(?!not\b)([\w.+-]+)$/i.exec(text);
	if (preferred) return preference(preferred[1], preferred[2]);
	const prefers =
		/^(?:i (?:now )?prefer|(?:(?:the )?user )?(?:now )?prefers) (?!not\b)([\w.+-]+(?: [\w.+-]+){0,2}?)(?: (?:as (?:my |the )?|for )([a-z][\w-]*(?: [\w-]+)*))?$/i.exec(
			text,
		);
	if (prefers) {
		if (prefers[2]) return preference(prefers[2], prefers[1]);
		return { subject: "user", predicate: "prefers", value: prefers[1], cardinality: "many" };
	}
	const setting =
		/^(?:the )?([a-z][\w.-]*(?: [a-z][\w.-]*)??) (is|isn't|is not|is no longer|no longer) (?:now )?(enabled|disabled|on|off)$/i.exec(
			text,
		);
	if (setting) {
		const enabled = /^(?:enabled|on)$/i.test(setting[3]);
		return {
			subject: setting[1],
			predicate: "enabled",
			value: String(enabled === /^is$/i.test(setting[2])),
			cardinality: "state",
		};
	}
	const component = text.replace(/^(?:(?:we|i|(?:the |this )?project) (?:now )?(?:uses?|runs?) |the )/i, "");
	const version =
		/^([a-z][\w.-]*?)(?:'s)?(?:(?: (?:current )?|[._-])(version))?(?: (?:is|uses|runs|is running|(is pinned to))(?: now)? |\s*[:=]\s*| )((?:version )?v?)(\d+(?:\.\d+){0,3}(?:-[\w.-]+)?)$/i.exec(
			component,
		);
	if (version) {
		const [, subject, label, pinned, prefix, value] = version;
		if (label || pinned || prefix) return { subject, predicate: "version", value, cardinality: "state" };
	}
	const assignment = /^([a-z_][\w.-]*)\s*=\s*([\w./+-]+)$/i.exec(text);
	if (assignment && /^(?:true|false|enabled|disabled|on|off)$/i.test(assignment[2])) {
		return {
			subject: assignment[1],
			predicate: "enabled",
			value: String(/^(?:true|enabled|on)$/i.test(assignment[2])),
			cardinality: "state",
		};
	}
	// SENSOR_GAIN=3 and “sensor gain is now 4” update the same field. An
	// unmarked noun phrase (“sensor gain is high”) needs interpretation.
	const field =
		/^([a-z][\w.-]*?)(?:'s)?(?: (current )?|[._-])([a-z][\w-]*)(?: is (now )?|(\s*[:=]\s*))(?!not\b)([\w./+-]+)$/i.exec(
			component,
		);
	if (field) {
		const [, subject, current, predicate, now, operator, value] = field;
		if (operator || now || current || correction) return { subject, predicate, value, cardinality: "state" };
	}
	if (assignment) {
		return { subject: assignment[1], predicate: "value", value: assignment[2], cardinality: "state" };
	}
}

function parseClaim(line: string): BeliefClaim | undefined {
	if (line.length > 512 || nonAssertion(line)) return;
	let text = line.trim().replace(/[.!]$/, "").replace(FAILED_ASSUMPTION, "");
	const sessionOnly = TEMPORARY.test(text);
	if (sessionOnly) text = text.replace(TEMPORARY, "").replace(/^[,: ]+|[, ]+$/g, "");
	const correction = CORRECTION.test(text) || FAILED_ASSUMPTION.test(line.trim());
	text = text
		.replace(CORRECTION, "")
		.replace(/^please +/i, "")
		.replace(/,? +(?:please|btw)$/i, "")
		.replace(/ +in *(settings|preferences|config)$/i, " in $1")
		.replace(/^turn (.+) (on|off)$/i, "turn $2 $1");
	const qualifier =
		/^(?:in|on|for|when) ([\w.-]+(?: [\w.-]+){0,3})[:,] +/i.exec(text) ??
		/ (?:(?<!^turn )on|in|when) ([\w.-]+(?: [\w.-]+){0,3})$/i.exec(text);
	if (qualifier) text = text.replace(qualifier[0], "");
	const corrected = text.replace(
		/(?:, not | not (?=v?\d)| instead of )[\w.+-]+(?: (?:milliseconds?|seconds?|secs?|minutes?|mins?|hours?|hrs?|days?))?$/i,
		"",
	);
	const claim = assertion(corrected, correction || corrected !== text);
	if (!claim) return;
	if (qualifier) claim.condition = qualifier[1];
	if (sessionOnly) claim.sessionOnly = true;
	const update = claim.cardinality === "single" && /\bnow\b/i.test(line);
	if (correction || update || corrected !== text || /\bno longer\b/i.test(line)) {
		claim.correction = true;
	}
	return claim;
}

/** Both paths consume the same scrubbed write; neither trusts provenance supplied inside the claim. */
function observationView(input: MnemopiRememberInput, options: MnemopiRememberOptions) {
	const item = typeof input === "string" ? undefined : input;
	const source = options.source ?? item?.source ?? "conversation";
	if (NON_AUTHOR.test(source)) return;
	const metadata = options.metadata ?? item?.metadata;
	const veracity = options.veracity ?? item?.veracity;
	const transcript = source === "coding-agent-transcript";
	const trust = options.trustTier ?? options.trust_tier ?? item?.trustTier ?? item?.trust_tier;
	let authority: BeliefObservation["authority"] = "inferred";
	if (veracity !== "inferred" && veracity !== "imported" && !/^(?:INFERRED|IMPORTED)$/i.test(trust ?? "")) {
		if (veracity === "tool" || /^(?:tool|coding-agent-(?:retain|learn|memory-edit))$/.test(source)) {
			authority = "tool";
		} else if (transcript || /^(?:conversation|user|coding-agent-memory-command)$/.test(source)) {
			authority = "user";
		}
	}
	const sessionOnly = (options.scope ?? item?.scope) === "session";
	const content = typeof input === "string" ? input : input.content;
	const claim = structuredClaim(metadata?.belief);
	if (metadata?.belief !== undefined && (!claim || transcript)) return;
	const extraction = options.extractText ?? options.extract_text ?? item?.extractText ?? item?.extract_text;
	const text = claim ? content : (extraction ?? (transcript ? undefined : content));
	if (!text) return;
	return { authority, content, text, transcript, claim, sessionOnly };
}

export interface SemanticInput {
	sourceId: string;
	sessionId: string;
	project: string;
	authority: BeliefObservation["authority"];
	text: string;
	sourceHash: string;
	claim?: BeliefClaim;
	sessionOnly?: boolean;
}

/** Hash stored prose, not the extraction view. Never send a truncated qualifier or a tool's raw proposal. */
export function semanticInput(
	sourceId: string,
	input: MnemopiRememberInput,
	options: MnemopiRememberOptions,
	sessionId: string,
	project: string,
): SemanticInput | undefined {
	if ((options.extract ?? (typeof input === "string" ? undefined : input.extract)) === false) return;
	const view = observationView(input, options);
	if (!view || view.authority === "inferred" || (view.authority === "tool" && !view.claim)) return;
	let text = "";
	for (const turn of turns(view.text, view.transcript)) {
		if (text) text += "\n\n";
		if (text.length + turn.length > 4096) return;
		text += turn;
	}
	if (!text.trim()) return;
	const claim = view.claim ?? (!text.includes("\n") ? parseClaim(text) : undefined);
	const sessionOnly = view.sessionOnly || claim?.sessionOnly || (!claim && TEMPORARY.test(text));
	if (sessionOnly && claim) claim.sessionOnly = true;
	return {
		sourceId,
		sessionId,
		project,
		authority: view.authority,
		text,
		sourceHash: new Bun.CryptoHasher("sha256").update(view.content).digest("hex"),
		...(claim && { claim }),
		...(sessionOnly && { sessionOnly }),
	};
}

/** Called only after storage succeeds, with the store's id and scrubbed write arguments. */
export function observeWrite(
	ledger: BeliefLedger,
	sourceId: string,
	input: MnemopiRememberInput,
	options: MnemopiRememberOptions,
	sessionId: string,
	project: string,
): void {
	const view = observationView(input, options);
	if (!view) return;
	const { authority } = view;
	const observe = (claim: BeliefClaim): void => {
		if (view.sessionOnly) claim.sessionOnly = true;
		if (authority === "inferred" || (authority === "tool" && !view.claim)) claim.correction = false;
		ledger.observe({ ...claim, sourceId, project, sessionId, authority });
	};
	if (view.claim) {
		observe(view.claim);
		return;
	}
	for (const turn of turns(view.text, view.transcript)) {
		// Don't detach an assignment from an unparsed heading on another line
		// (e.g. "For this session:" or "The failed assumption was:").
		if (!turn.includes("\n")) {
			const claim = parseClaim(turn);
			if (claim) observe(claim);
			continue;
		}
		const claims = turn.trim().split(/\r?\n/).map(parseClaim);
		if (claims.every(claim => claim !== undefined)) {
			for (const claim of claims) observe(claim);
		}
	}
}

interface Extraction {
	id: number;
	factId: string | null;
	sourceId: string | null;
	session: string;
	subject: string | null;
	predicate: string | null;
	value: string | null;
}

interface Origin {
	content: string;
	source: string;
	sessionId: string;
	cwd: string | null;
	global: number;
	scope: string;
	messageCount: number | null;
}

/** The extractor also writes dates, metrics and bare version numbers to facts.
 * Only use actual triples or complete, independently intelligible fact strings. */
function inferredClaim(row: Extraction): BeliefClaim | undefined {
	if (!row.subject?.trim() || !row.predicate?.trim() || !row.value?.trim()) return;
	if (row.subject.length + row.predicate.length + row.value.length > 512) return;
	const subject = redactMemorySecrets(row.subject.trim());
	const predicate = redactMemorySecrets(row.predicate.trim());
	const value = redactMemorySecrets(row.value.trim());
	if (subject === "fact" && predicate === "entity") return parseClaim(value);
	if (predicate === "date" || predicate === "metric" || subject === "version") return;
	if (nonAssertion(`${subject} ${predicate} ${value}`) || TEMPORARY.test(value)) return;
	if (predicate === "is") return assertion(`${subject} is ${value}`) ?? { subject, predicate, value };
	return { subject, predicate, value };
}

// A delayed extraction has no edit revision and may have lost a qualifier. Require
// the value to be grounded in a live, unambiguous user turn, not an assistant answer.
function grounded(claim: BeliefClaim, origin: Origin): boolean {
	const transcript = origin.source === "coding-agent-transcript";
	const subject = claim.subject.toLowerCase();
	const value = claim.value.toLowerCase();
	for (const turn of turns(origin.content, transcript, origin.messageCount ?? undefined)) {
		if (nonAssertion(turn) || TEMPORARY.test(turn)) continue;
		if (/\b(?:assumed|thought|expected|not|instead|was|were|no longer|when|while|in|for|on)\b/i.test(turn)) continue;
		const text = turn.toLowerCase();
		if (subject !== "user" && subject !== "project" && !text.includes(subject)) continue;
		if (claim.predicate === "enabled") {
			const state = parseClaim(turn);
			if (state?.predicate === "enabled" && state.subject.toLowerCase() === subject && state.value === value) {
				return true;
			}
			continue;
		}
		// Vim isn't evidence for "vi", and pnpm isn't evidence for "npm".
		for (let i = text.indexOf(value); i >= 0; i = text.indexOf(value, i + 1)) {
			if (!/[\p{L}\p{N}_-]/u.test(text.charAt(i - 1)) && !/[\p{L}\p{N}_-]/u.test(text.charAt(i + value.length))) {
				return true;
			}
		}
	}
	return false;
}

interface LegacyTranscript {
	cursor: number;
	id: string | null;
	content: string | null;
	cwd: string | null;
	sessionId: string | null;
	messageCount: number | null;
}

/** Older OMS episodes predate the turn parser. Read one page, newest first,
 * and only trust complete frames with the original writer's provenance.
 * No re-embedding, model calls, writes to memories, or duplication of facts. */
function backfillTranscripts(ledger: BeliefLedger, db: Database, bank: string): void {
	db.run("CREATE TABLE IF NOT EXISTS belief_transcript_cursor (bank TEXT PRIMARY KEY, before_row INTEGER NOT NULL)");
	const before = db
		.query<{ before_row: number }, [string]>("SELECT before_row FROM belief_transcript_cursor WHERE bank = ?")
		.get(bank)?.before_row;
	if (before === 0) return;
	// Page before filtering so a bank with no legacy episodes does not
	// require a table scan. The left join preserves the seek position.
	const rows = db
		.query<LegacyTranscript, [number, string]>(`
		SELECT page.cursor, id, content, json_extract(metadata_json, '$.cwd') AS cwd,
			json_extract(metadata_json, '$.session_id') AS sessionId,
			json_extract(metadata_json, '$.message_count') AS messageCount
		FROM (SELECT rowid AS cursor FROM working_memory WHERE rowid < ? ORDER BY rowid DESC LIMIT 32) page
		LEFT JOIN working_memory w ON w.rowid = page.cursor
			AND session_id = ? AND source = 'coding-agent-transcript'
			AND scope = 'bank' AND trust_tier = 'STATED' AND veracity = 'unknown'
			AND superseded_by IS NULL AND (valid_until IS NULL OR julianday(valid_until) > julianday('now'))
			AND json_valid(metadata_json) AND json_type(metadata_json, '$.user_turn') IS NULL
			AND json_type(metadata_json, '$.source_id') = 'text' AND json_type(metadata_json, '$.belief') IS NULL
			AND json_extract(metadata_json, '$.message_count') BETWEEN 1 AND 64
			AND length(CAST(content AS BLOB)) <= 65536
		ORDER BY page.cursor DESC
	`)
		.all(before ?? Number.MAX_SAFE_INTEGER, bank);
	for (const row of rows) {
		if (!row.id || !row.content || !row.messageCount) continue;
		if (typeof row.cwd !== "string" || !path.isAbsolute(row.cwd)) continue;
		if (typeof row.sessionId !== "string" || !row.sessionId || ledger.isRetiredSource(row.id)) continue;
		const project = path.resolve(row.cwd);
		for (const text of turns(row.content, true, row.messageCount)) {
			observeWrite(ledger, row.id, redactMemorySecrets(text), { source: "user" }, row.sessionId, project);
		}
	}
	db.run("INSERT OR REPLACE INTO belief_transcript_cursor (bank, before_row) VALUES (?, ?)", [
		bank,
		rows.length === 32 ? rows[31].cursor : 0,
	]);
}

interface Cursor {
	kg: number;
	fact: number;
	factId: string | null;
}

/**
 * Consume at most one page per stream, including rejected/orphaned rows. The
 * ledger orders by the original memory's timestamp, not async completion order.
 * facts has no AUTOINCREMENT: verify its anchor before seeking past reused rowids.
 */
export function syncExtracted(ledger: BeliefLedger, db: Database, bank: string, project: string): void {
	db.run(`CREATE TABLE IF NOT EXISTS belief_extraction_cursor (
		bank TEXT PRIMARY KEY, kg INTEGER NOT NULL, fact INTEGER NOT NULL, fact_id TEXT
	)`);
	db.transaction(() => {
		backfillTranscripts(ledger, db, bank);
		const cursor = db
			.query<Cursor, [string]>(`
			SELECT kg, CASE WHEN fact_id = (SELECT fact_id FROM facts WHERE rowid = fact)
				THEN fact ELSE 0 END AS fact, fact_id AS factId
			FROM belief_extraction_cursor WHERE bank = ?
		`)
			.get(bank);
		const kg = db
			.query<Extraction, [number]>(`
			SELECT id, NULL AS factId, source_memory_id AS sourceId, session_id AS session,
				subject, predicate, object AS value FROM memoria_kg WHERE id > ? ORDER BY id LIMIT 64
		`)
			.all(cursor?.kg ?? 0);
		const facts = db
			.query<Extraction, [number]>(`
			SELECT rowid AS id, fact_id AS factId, source_msg_id AS sourceId, session_id AS session,
				subject, predicate, object AS value FROM facts WHERE rowid > ? ORDER BY rowid LIMIT 64
		`)
			.all(cursor?.fact ?? 0);
		if (!kg.length && !facts.length) return;
		const source = db.query<Origin, [string, string]>(`
			SELECT content, COALESCE(source, '') AS source, scope,
				COALESCE(json_extract(metadata_json, '$.session_id'), session_id) AS sessionId,
				json_extract(metadata_json, '$.message_count') AS messageCount,
				json_extract(metadata_json, '$.cwd') AS cwd, json_type(metadata_json, '$.beliefGlobal') = 'true' AS global
			FROM working_memory WHERE id = ? AND session_id = ? AND superseded_by IS NULL
				AND (valid_until IS NULL OR julianday(valid_until) > julianday('now'))
				AND CASE WHEN json_valid(metadata_json) THEN json_type(metadata_json, '$.belief') IS NULL ELSE 0 END
		`);
		for (const rows of [kg, facts]) {
			for (const row of rows) {
				if (!row.sourceId) continue;
				const claim = inferredClaim(row);
				if (!claim) continue;
				const origin = source.get(row.sourceId, row.session);
				if (!origin || NON_AUTHOR.test(origin.source) || typeof origin.sessionId !== "string") continue;
				// A bank cursor can encounter another project's delayed extraction.
				// Never attach an unscoped or foreign source to the reader's cwd.
				let sourceProject = "";
				if (!origin.global) {
					if (typeof origin.cwd !== "string" || !path.isAbsolute(origin.cwd)) continue;
					sourceProject = origin.cwd === project ? project : path.resolve(origin.cwd);
				}
				if (!grounded(claim, origin)) continue;
				ledger.observe({
					...claim,
					correction: false,
					sessionOnly: claim.sessionOnly || origin.scope === "session",
					authority: "inferred",
					sessionId: origin.sessionId,
					project: sourceProject,
					sourceId: row.sourceId,
				});
			}
		}
		const last = facts.at(-1);
		db.run(
			`INSERT OR REPLACE INTO belief_extraction_cursor (bank, kg, fact, fact_id)
			VALUES (?, ?, ?, ?)`,
			[
				bank,
				kg.at(-1)?.id ?? cursor?.kg ?? 0,
				last?.id ?? cursor?.fact ?? 0,
				last?.factId ?? cursor?.factId ?? null,
			],
		);
	})();
}
