/**
 * Scheduled prompts: session-local jobs that inject a prompt on a schedule.
 * One scheduler serves two commands:
 * - `/heartbeat` — once (`in 10m`, `at <ISO>`), on an interval (`every 5m`), or
 *   on a five-field cron expression (`0 9 * * 1`, `@hourly`); the prompt is
 *   wrapped so the model knows the turn is machine-initiated.
 * - `/schedule` — one prompt at a duration (`2h30m`), a clock time (`14:05`) or
 *   the current provider's rate-limit reset (`reset`); sent as the user's own
 *   turn, queued behind a running one.
 *
 * The job store is a JSON file next to the session's `.jsonl` history; the
 * timer loop lives in the live session process (no daemon). Delivery maps onto
 * the session's existing input paths: "steer" interrupts the current turn,
 * "follow_up" waits for it to finish (both start a turn when the session is
 * idle).
 *
 * Crash safety: `nextFireAt` is persisted and each due job is claimed —
 * advanced and written to disk — BEFORE its prompt is delivered. A restart
 * therefore never re-fires a delivered job, and a job whose fire time passed
 * while the process was down fires exactly once, late, with the next
 * occurrence computed from "now" rather than replaying every missed slot.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { resolveUsedFraction, type UsageLimit } from "@oh-my-soup/pi-ai";
import { formatDuration, sanitizeText } from "@oh-my-soup/pi-utils";
import { TRUNCATE_LENGTHS } from "../utils/render-utils";
import { singleLine, truncateToWidth } from "../utils/text-width";
import { formatSlowModeResetClock } from "./anthropic-slow-mode";

export type ScheduledPromptStatus = "active" | "paused" | "completed" | "cancelled";
export type ScheduledPromptScheduleKind = "once" | "interval" | "cron";
/** "steer" interrupts the current turn; "follow_up" waits for it to finish. */
export type ScheduledPromptDeliveryMode = "steer" | "follow_up";
/**
 * Which command created a job. A `/heartbeat` job's prompt is wrapped as an
 * automated turn; a `/schedule` job's prompt is sent verbatim as the user's turn.
 */
export type ScheduledPromptOrigin = "heartbeat" | "schedule";
/** What happened to a due prompt handed to the session. */
export type ScheduledPromptDelivery =
	/** The session took it (started a turn or queued it), or refused it and handed the text back. */
	| "done"
	/** The session cannot take a prompt right now (compaction, turn setup); try again shortly. */
	| "busy";

export interface ScheduledPromptSchedule {
	kind: ScheduledPromptScheduleKind;
	/** Human-readable schedule text as entered ("every 5m", "0 9 * * 1", "in 2h"). */
	expression: string;
	/** Interval period; present only for kind "interval". */
	intervalMs?: number;
}

export interface ScheduledPromptJob {
	id: string;
	status: ScheduledPromptStatus;
	/** Owning session id; jobs only fire inside their own session. */
	sessionId: string;
	label?: string;
	prompt: string;
	deliveryMode: ScheduledPromptDeliveryMode;
	/** Absent on jobs stored before `/schedule` existed: those are heartbeats. */
	origin?: ScheduledPromptOrigin;
	schedule: ScheduledPromptSchedule;
	createdAt: string;
	updatedAt: string;
	/** Next due time (ISO). Undefined for completed/cancelled jobs. */
	nextFireAt?: string;
	lastFiredAt?: string;
	lastError?: string;
	runCount: number;
}

export interface CreateScheduledPromptInput {
	sessionId: string;
	/** Schedule expression; with `dueAt` it is only the label shown for the one-shot (`2h30m`, `reset`). */
	scheduleText: string;
	prompt: string;
	label?: string;
	deliveryMode?: ScheduledPromptDeliveryMode;
	origin?: ScheduledPromptOrigin;
	/** Fire once at this time instead of parsing `scheduleText`. */
	dueAt?: Date;
	now?: Date;
}

export const SCHEDULED_PROMPTS_FILENAME = "scheduled-prompts.json";
export const DEFAULT_SCHEDULED_PROMPT_DELIVERY: ScheduledPromptDeliveryMode = "follow_up";
export const DEFAULT_MAX_SCHEDULED_PROMPT_JOBS = 8;
/** `/schedule reset` fires this long after a rate-limit reset, so the first request does not race the provider's clock. */
export const RESET_GRACE_MS = 30_000;
/** How long a due prompt waits before trying again while the session cannot take it (compaction, turn setup). */
export const BUSY_RETRY_MS = 2_000;

const MAX_TIMEOUT_MS = 2_147_483_647;
const ONE_SECOND_MS = 1000;
const ONE_MINUTE_MS = 60_000;
const MIN_INTERVAL_MS = 10 * ONE_SECOND_MS;

// ═══════════════════════════════════════════════════════════════════════════
// Schedule parsing
// ═══════════════════════════════════════════════════════════════════════════

const UNIT_RE = "s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours";
const DAY_UNIT_RE = `${UNIT_RE}|d|day|days`;

function unitToMs(unit: string): number {
	const u = unit.toLowerCase();
	if (u.startsWith("s")) return ONE_SECOND_MS;
	if (u.startsWith("m")) return ONE_MINUTE_MS;
	if (u.startsWith("h")) return 60 * ONE_MINUTE_MS;
	return 24 * 60 * ONE_MINUTE_MS;
}

function stripMatchingQuotes(value: string): string {
	if (
		value.length >= 2 &&
		((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'")))
	) {
		return value.slice(1, -1);
	}
	return value;
}

/**
 * Parse a schedule expression into a normalized schedule plus its first fire
 * time. Accepts `in N <unit>`, `at <ISO date>`, `every N <unit>`,
 * `@hourly`-style aliases, and five-field cron expressions.
 */
export function parseScheduledPromptSchedule(
	input: string,
	now = new Date(),
): { schedule: ScheduledPromptSchedule; nextFireAt: Date } {
	const text = stripMatchingQuotes(input.trim());
	if (!text) throw new Error("Schedule cannot be empty");

	const inMatch = new RegExp(`^in\\s+(\\d+)\\s*(${DAY_UNIT_RE})$`, "i").exec(text);
	if (inMatch) {
		const amount = Number.parseInt(inMatch[1] ?? "", 10);
		return {
			schedule: { kind: "once", expression: text },
			nextFireAt: new Date(now.getTime() + amount * unitToMs(inMatch[2] ?? "")),
		};
	}

	const everyMatch = new RegExp(`^(?:every|each)\\s+(\\d+)\\s*(${UNIT_RE})$`, "i").exec(text);
	if (everyMatch) {
		const amount = Number.parseInt(everyMatch[1] ?? "", 10);
		const intervalMs = amount * unitToMs(everyMatch[2] ?? "");
		if (intervalMs < MIN_INTERVAL_MS) {
			throw new Error("Recurring interval must be at least 10 seconds");
		}
		return {
			schedule: { kind: "interval", expression: text, intervalMs },
			nextFireAt: new Date(now.getTime() + intervalMs),
		};
	}

	if (text.toLowerCase().startsWith("at ")) {
		const when = new Date(text.slice(3).trim());
		if (!Number.isFinite(when.getTime())) {
			throw new Error("Invalid one-shot schedule. Use: at <ISO date>");
		}
		if (when.getTime() <= now.getTime()) {
			throw new Error("One-shot schedule must be in the future");
		}
		return { schedule: { kind: "once", expression: text }, nextFireAt: when };
	}

	const expression = normalizeCronAlias(text);
	const nextFireAt = nextCronFireAfter(expression, now);
	return { schedule: { kind: "cron", expression }, nextFireAt };
}

/**
 * Next occurrence strictly after `after`. Returns undefined for "once"
 * schedules — they never recur.
 */
export function nextFireAfter(schedule: ScheduledPromptSchedule, after: Date): Date | undefined {
	if (schedule.kind === "once") return undefined;
	if (schedule.kind === "interval") {
		if (!schedule.intervalMs || schedule.intervalMs <= 0) {
			throw new Error(`Invalid interval schedule: ${schedule.expression}`);
		}
		return new Date(after.getTime() + schedule.intervalMs);
	}
	return nextCronFireAfter(schedule.expression, after);
}

// ── Tiny vendored five-field cron matcher (minute hour day month weekday) ──

interface CronFields {
	minute: Set<number>;
	hour: Set<number>;
	dayOfMonth: Set<number>;
	month: Set<number>;
	dayOfWeek: Set<number>;
}

function nextCronFireAfter(expression: string, after: Date): Date {
	const fields = parseCronExpression(expression);
	const candidate = new Date(after.getTime());
	candidate.setSeconds(0, 0);
	candidate.setMinutes(candidate.getMinutes() + 1);

	const deadline = candidate.getTime() + 366 * 24 * 60 * ONE_MINUTE_MS;
	while (candidate.getTime() <= deadline) {
		if (matchesCronFields(candidate, fields)) return candidate;
		candidate.setMinutes(candidate.getMinutes() + 1);
	}
	throw new Error(`Cron schedule did not match within one year: ${expression}`);
}

function parseCronExpression(expression: string): CronFields {
	const parts = expression.trim().split(/\s+/);
	if (parts.length !== 5) {
		throw new Error(
			"Unsupported schedule. Use 'every 5m', 'in 10m', 'at <ISO date>', @hourly, or five cron fields: minute hour day month weekday",
		);
	}
	return {
		minute: parseCronField(parts[0] ?? "", 0, 59),
		hour: parseCronField(parts[1] ?? "", 0, 23),
		dayOfMonth: parseCronField(parts[2] ?? "", 1, 31),
		month: parseCronField(parts[3] ?? "", 1, 12),
		dayOfWeek: parseCronField(parts[4] ?? "", 0, 7),
	};
}

function parseCronField(field: string, min: number, max: number): Set<number> {
	const values = new Set<number>();
	for (const part of field.split(",")) {
		if (!part) throw new Error(`Invalid cron field: ${field}`);
		const [rangeText, stepText] = part.split("/");
		const step = stepText === undefined ? 1 : parseCronNumber(stepText, 1, max);
		let start: number;
		let end: number;
		if (rangeText === "*") {
			start = min;
			end = max;
		} else if (rangeText?.includes("-")) {
			const [startText, endText] = rangeText.split("-");
			start = parseCronNumber(startText, min, max);
			end = parseCronNumber(endText, min, max);
			if (start > end) throw new Error(`Invalid cron range: ${rangeText}`);
		} else {
			start = parseCronNumber(rangeText, min, max);
			end = start;
		}
		for (let value = start; value <= end; value += step) {
			values.add(value);
		}
	}
	return values;
}

function parseCronNumber(value: string | undefined, min: number, max: number): number {
	if (!value || !/^\d+$/.test(value)) throw new Error(`Invalid cron number: ${value ?? ""}`);
	const parsed = Number.parseInt(value, 10);
	if (parsed < min || parsed > max) throw new Error(`Cron number out of range: ${value}`);
	return parsed;
}

function matchesCronFields(date: Date, fields: CronFields): boolean {
	const day = date.getDay();
	const dayMatches = fields.dayOfWeek.has(day) || (day === 0 && fields.dayOfWeek.has(7));
	return (
		fields.minute.has(date.getMinutes()) &&
		fields.hour.has(date.getHours()) &&
		fields.dayOfMonth.has(date.getDate()) &&
		fields.month.has(date.getMonth() + 1) &&
		dayMatches
	);
}

function normalizeCronAlias(text: string): string {
	switch (text) {
		case "@hourly":
			return "0 * * * *";
		case "@daily":
			return "0 0 * * *";
		case "@weekly":
			return "0 0 * * 0";
		case "@monthly":
			return "0 0 1 * *";
		default:
			return text;
	}
}

// ═══════════════════════════════════════════════════════════════════════════
// /heartbeat argument grammar
// ═══════════════════════════════════════════════════════════════════════════

export type ParsedHeartbeatArgs =
	| { kind: "status" }
	| {
			kind: "set";
			scheduleText: string;
			prompt: string;
			deliveryMode?: ScheduledPromptDeliveryMode;
	  };

const HEARTBEAT_USAGE = "Usage: /heartbeat <interval|cron> <prompt> [--steer|--follow-up]";

function parseDeliveryToken(token: string): ScheduledPromptDeliveryMode {
	const normalized = token.toLowerCase().replace("-", "_");
	if (normalized === "steer" || normalized === "follow_up") return normalized;
	throw new Error('Delivery mode must be "steer" or "follow-up"');
}

/** Strip `--steer` / `--follow-up` / `--deliver <mode>` flags anywhere in the text. */
function consumeDeliveryFlags(text: string): { deliveryMode?: ScheduledPromptDeliveryMode; rest: string } {
	let deliveryMode: ScheduledPromptDeliveryMode | undefined;
	const rest = text
		.replace(/(^|\s)--deliver(?:=|\s+)(\S+)(?=\s|$)/gi, (_all, lead: string, token: string) => {
			deliveryMode = parseDeliveryToken(token);
			return lead;
		})
		.replace(/(^|\s)--(steer|follow[-_]up)(?=\s|$)/gi, (_all, lead: string, token: string) => {
			deliveryMode = parseDeliveryToken(token);
			return lead;
		})
		.trim();
	return { deliveryMode, rest };
}

/**
 * Consume a leading schedule from heartbeat arguments. Recognizes
 * `every/each N <unit>`, `in N <unit>`, `at <ISO>`, bare `N<unit>` shorthand
 * (`5m` → `every 5m`), `@hourly` aliases, quoted cron expressions, and bare
 * five-field cron prefixes.
 */
function consumeLeadingSchedule(text: string): { scheduleText: string; rest: string } | undefined {
	const every = new RegExp(`^(?:every|each)\\s+\\d+\\s*(?:${UNIT_RE})\\b`, "i").exec(text);
	if (every) return { scheduleText: every[0], rest: text.slice(every[0].length).trim() };

	const inOnce = new RegExp(`^in\\s+\\d+\\s*(?:${DAY_UNIT_RE})\\b`, "i").exec(text);
	if (inOnce) return { scheduleText: inOnce[0], rest: text.slice(inOnce[0].length).trim() };

	const at = /^at\s+(\S+)/i.exec(text);
	if (at) return { scheduleText: at[0], rest: text.slice(at[0].length).trim() };

	const bare = new RegExp(`^(\\d+\\s*(?:${UNIT_RE}))(?:\\s+|$)`, "i").exec(text);
	if (bare) return { scheduleText: `every ${(bare[1] ?? "").trim()}`, rest: text.slice(bare[0].length).trim() };

	const alias = /^(@hourly|@daily|@weekly|@monthly)\b/i.exec(text);
	if (alias) return { scheduleText: alias[1] ?? "", rest: text.slice(alias[0].length).trim() };

	const quoted = /^(?:"([^"]+)"|'([^']+)')\s*/.exec(text);
	if (quoted) {
		return { scheduleText: quoted[1] ?? quoted[2] ?? "", rest: text.slice(quoted[0].length).trim() };
	}

	// Bare five-field cron prefix: consume the first five tokens when they parse.
	const tokens = text.split(/\s+/);
	if (tokens.length >= 6) {
		const candidate = tokens.slice(0, 5).join(" ");
		try {
			parseCronExpression(normalizeCronAlias(candidate));
			return { scheduleText: candidate, rest: tokens.slice(5).join(" ").trim() };
		} catch {
			// fall through: not a cron prefix
		}
	}
	return undefined;
}

/** Parse `/heartbeat` arguments: empty → status, otherwise `<schedule> <prompt>`. */
export function parseHeartbeatArgs(args: string): ParsedHeartbeatArgs {
	const flags = consumeDeliveryFlags(args.trim());
	const text = flags.rest;
	if (!text || text === "status") return { kind: "status" };

	const schedule = consumeLeadingSchedule(text);
	if (!schedule) throw new Error(HEARTBEAT_USAGE);
	const prompt = stripMatchingQuotes(schedule.rest.trim());
	if (!prompt) throw new Error(HEARTBEAT_USAGE);
	return {
		kind: "set",
		scheduleText: schedule.scheduleText,
		prompt,
		...(flags.deliveryMode ? { deliveryMode: flags.deliveryMode } : {}),
	};
}

/** One-line summary used by `/heartbeat` and `/heartbeats list`. */
export function formatScheduledPromptJob(job: ScheduledPromptJob): string {
	const next = job.nextFireAt ? new Date(job.nextFireAt).toLocaleString() : "-";
	const last = job.lastFiredAt ? new Date(job.lastFiredAt).toLocaleString() : "-";
	const preview = job.prompt.replace(/\s+/g, " ").slice(0, 60);
	const label = job.label ? ` "${job.label}"` : "";
	const error = job.lastError ? ` error=${job.lastError}` : "";
	return `${job.id} ${job.status}${label} [${job.schedule.expression}, ${job.deliveryMode}] next=${next} last=${last} runs=${job.runCount} — ${preview}${error}`;
}

// ═══════════════════════════════════════════════════════════════════════════
// Store
// ═══════════════════════════════════════════════════════════════════════════

interface ScheduledPromptsFile {
	version: 1;
	jobs: ScheduledPromptJob[];
}

function isScheduledPromptJob(value: unknown): value is ScheduledPromptJob {
	if (typeof value !== "object" || value === null) return false;
	const job = value as Record<string, unknown>;
	return (
		typeof job.id === "string" &&
		typeof job.sessionId === "string" &&
		typeof job.prompt === "string" &&
		typeof job.status === "string" &&
		typeof job.schedule === "object" &&
		job.schedule !== null
	);
}

/**
 * JSON-file job store. The file lives next to the session history (one file
 * per session directory, shared by every session in that project); each
 * mutation rewrites atomically via temp-file + rename. When constructed
 * without a path (non-persistent sessions) the store is memory-only.
 */
export class ScheduledPromptStore {
	readonly #filePath: string | undefined;
	#memory: ScheduledPromptJob[] = [];

	constructor(filePath?: string) {
		this.#filePath = filePath;
	}

	get filePath(): string | undefined {
		return this.#filePath;
	}

	/** All jobs in the store, across sessions. */
	load(): ScheduledPromptJob[] {
		if (!this.#filePath) return [...this.#memory];
		let raw: string;
		try {
			raw = fs.readFileSync(this.#filePath, "utf8");
		} catch {
			return [];
		}
		try {
			const parsed = JSON.parse(raw) as Partial<ScheduledPromptsFile>;
			if (!Array.isArray(parsed.jobs)) return [];
			return parsed.jobs.filter(isScheduledPromptJob);
		} catch {
			// Corrupt store: treat as empty rather than crashing the session.
			return [];
		}
	}

	#write(jobs: ScheduledPromptJob[]): void {
		if (!this.#filePath) {
			this.#memory = jobs;
			return;
		}
		const payload: ScheduledPromptsFile = { version: 1, jobs };
		const dir = path.dirname(this.#filePath);
		fs.mkdirSync(dir, { recursive: true });
		const tmp = `${this.#filePath}.${process.pid}.${Date.now().toString(36)}.tmp`;
		fs.writeFileSync(tmp, `${JSON.stringify(payload, null, "\t")}\n`, "utf8");
		fs.renameSync(tmp, this.#filePath);
	}

	listForSession(sessionId: string, includeInactive = false): ScheduledPromptJob[] {
		return this.load()
			.filter(
				job =>
					job.sessionId === sessionId && (includeInactive || job.status === "active" || job.status === "paused"),
			)
			.sort((a, b) => (a.nextFireAt ?? "\uffff").localeCompare(b.nextFireAt ?? "\uffff"));
	}

	create(input: CreateScheduledPromptInput): ScheduledPromptJob {
		const now = input.now ?? new Date();
		const prompt = input.prompt.trim();
		if (!prompt) throw new Error("Scheduled prompt cannot be empty");
		const parsed: { schedule: ScheduledPromptSchedule; nextFireAt: Date } = input.dueAt
			? { schedule: { kind: "once", expression: input.scheduleText.trim() }, nextFireAt: input.dueAt }
			: parseScheduledPromptSchedule(input.scheduleText, now);
		const nowIso = now.toISOString();
		const job: ScheduledPromptJob = {
			id: `hb-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
			status: "active",
			sessionId: input.sessionId,
			label: input.label?.trim() || undefined,
			prompt,
			deliveryMode: input.deliveryMode ?? DEFAULT_SCHEDULED_PROMPT_DELIVERY,
			origin: input.origin ?? "heartbeat",
			schedule: parsed.schedule,
			createdAt: nowIso,
			updatedAt: nowIso,
			nextFireAt: parsed.nextFireAt.toISOString(),
			runCount: 0,
		};
		this.#write([...this.load(), job]);
		return job;
	}

	/** Apply `mutate` to the matching job and persist. Returns the updated job. */
	update(
		id: string,
		mutate: (job: ScheduledPromptJob) => ScheduledPromptJob,
		now = new Date(),
	): ScheduledPromptJob | undefined {
		let updated: ScheduledPromptJob | undefined;
		const jobs = this.load().map(job => {
			if (job.id !== id) return job;
			updated = { ...mutate(job), updatedAt: now.toISOString() };
			return updated;
		});
		if (updated) this.#write(jobs);
		return updated;
	}

	/**
	 * Claim every due job for `sessionId`: advance `nextFireAt` (or complete
	 * one-shot jobs), bump counters, and PERSIST before returning the claimed
	 * snapshots. Recurrences are computed from `now`, so slots missed while the
	 * process was down collapse into this single late fire — never a storm —
	 * and a restart after the claim never fires the same slot twice.
	 */
	claimDue(sessionId: string, now = new Date()): ScheduledPromptJob[] {
		const claimed: ScheduledPromptJob[] = [];
		const jobs = this.load().map(job => {
			if (job.sessionId !== sessionId || job.status !== "active") return job;
			if (job.nextFireAt === undefined || Date.parse(job.nextFireAt) > now.getTime()) return job;
			const next = nextFireAfter(job.schedule, now);
			const advanced: ScheduledPromptJob = {
				...job,
				status: next ? "active" : "completed",
				nextFireAt: next?.toISOString(),
				lastFiredAt: now.toISOString(),
				lastError: undefined,
				updatedAt: now.toISOString(),
				runCount: job.runCount + 1,
			};
			claimed.push(advanced);
			return advanced;
		});
		if (claimed.length > 0) this.#write(jobs);
		return claimed;
	}

	/** Earliest due time among this session's active jobs. */
	nextFireAt(sessionId: string): Date | undefined {
		let earliest: number | undefined;
		for (const job of this.load()) {
			if (job.sessionId !== sessionId || job.status !== "active" || job.nextFireAt === undefined) continue;
			const at = Date.parse(job.nextFireAt);
			if (!Number.isFinite(at)) continue;
			if (earliest === undefined || at < earliest) earliest = at;
		}
		return earliest === undefined ? undefined : new Date(earliest);
	}
}

// ═══════════════════════════════════════════════════════════════════════════
// Scheduler
// ═══════════════════════════════════════════════════════════════════════════

/** Capabilities the scheduler borrows from its owning session. */
export interface ScheduledPromptSchedulerHost {
	sessionId(): string;
	isDisposed(): boolean;
	/** Master switch (`scheduledPrompts.enabled`). Checked at fire time. */
	enabled(): boolean;
	/** Cap on live (active+paused) jobs per session (`scheduledPrompts.maxJobs`). */
	maxJobs(): number;
	/**
	 * Inject the prompt via the session's input paths. "busy" (or a rejection the
	 * session reports as busy) hands the job back unfired; it is offered again after
	 * {@link BUSY_RETRY_MS}. May throw (recorded as lastError).
	 */
	deliver(
		job: ScheduledPromptJob,
		promptText: string,
		mode: ScheduledPromptDeliveryMode,
	): Promise<ScheduledPromptDelivery>;
	onError?(job: ScheduledPromptJob, error: unknown): void;
	/** Called after a job is created, e.g. so a fresh session is written to disk and can be resumed. */
	created?(job: ScheduledPromptJob): void;
	now?(): Date;
	/** Run `fire` after `delayMs`; the returned function cancels it. Defaults to an unref'd `setTimeout`. */
	setTimer?(fire: () => void, delayMs: number): () => void;
}

function systemSetTimer(fire: () => void, delayMs: number): () => void {
	const timer = setTimeout(fire, delayMs);
	// Never keep a finished process alive just for a heartbeat.
	timer.unref?.();
	return () => clearTimeout(timer);
}

/**
 * Session-hosted timer loop: arms one timer for the next due job, rearms after
 * every mutation and every fire, and delivers claimed jobs through the host.
 * `start()` performs catch-up (jobs due while the process was down fire once,
 * late). Serves both `/heartbeat` and `/schedule`.
 */
export class ScheduledPromptScheduler {
	readonly #store: ScheduledPromptStore;
	readonly #host: ScheduledPromptSchedulerHost;
	readonly #listeners = new Set<() => void>();
	#cancelTimer: (() => void) | undefined;
	#firing = false;
	#stopped = true;
	/** Bumped by {@link reload}: a delivery that spans it belongs to the old session. */
	#generation = 0;
	/** Epoch ms before which due jobs are not offered again (busy session, master switch off). */
	#retryAt = 0;
	/** Live jobs of the current session, soonest first; dropped on every change. */
	#live: readonly ScheduledPromptJob[] | undefined;

	constructor(store: ScheduledPromptStore, host: ScheduledPromptSchedulerHost) {
		this.#store = store;
		this.#host = host;
	}

	get store(): ScheduledPromptStore {
		return this.#store;
	}

	/** Live (active and paused) jobs of this session, soonest first. */
	get prompts(): readonly ScheduledPromptJob[] {
		this.#live ??= this.list();
		return this.#live;
	}

	/** Begin the timer loop. Due-on-load jobs fire on the next tick (once, late). Idempotent. */
	start(): void {
		this.#stopped = false;
		this.#arm();
	}

	stop(): void {
		this.#stopped = true;
		this.#cancelTimer?.();
		this.#cancelTimer = undefined;
	}

	/** Re-read the session's jobs after the session changed (resume, `/new`, a fork). */
	reload(): void {
		this.#generation++;
		this.#retryAt = 0;
		this.#changed();
	}

	/** Called after every change to the job list; returns the unsubscribe. */
	subscribe(listener: () => void): () => void {
		this.#listeners.add(listener);
		return () => this.#listeners.delete(listener);
	}

	list(includeInactive = false): ScheduledPromptJob[] {
		return this.#store.listForSession(this.#host.sessionId(), includeInactive);
	}

	create(input: Omit<CreateScheduledPromptInput, "sessionId">): ScheduledPromptJob {
		if (!this.#host.enabled()) {
			throw new Error("Scheduled prompts are disabled (scheduledPrompts.enabled)");
		}
		const live = this.list().length;
		const max = this.#host.maxJobs();
		if (live >= max) {
			throw new Error(
				`Scheduled prompt limit reached (${live}/${max}). Cancel one with /heartbeats cancel <id> or /schedule cancel <id>.`,
			);
		}
		const job = this.#store.create({ now: this.#now(), ...input, sessionId: this.#host.sessionId() });
		this.#host.created?.(job);
		this.#changed();
		return job;
	}

	/** `/schedule <when> <prompt>`: send `text` verbatim as the user's turn once, at `dueAt` (epoch ms). */
	add(text: string, dueAt: number, when = new Date(dueAt).toISOString()): ScheduledPromptJob {
		return this.create({
			scheduleText: when,
			prompt: text,
			origin: "schedule",
			deliveryMode: "follow_up",
			dueAt: new Date(dueAt),
			now: this.#now(),
		});
	}

	pause(id: string): ScheduledPromptJob | undefined {
		const job = this.#resolve(id);
		if (job?.status !== "active") return undefined;
		const updated = this.#store.update(job.id, j => ({
			...j,
			status: "paused",
			nextFireAt: undefined,
		}));
		this.#changed();
		return updated;
	}

	resume(id: string): ScheduledPromptJob | undefined {
		const job = this.#resolve(id);
		if (job?.status !== "paused") return undefined;
		const now = this.#now();
		// Recurring schedules resume from now; a paused one-shot fires immediately
		// (once, late) rather than silently never firing.
		const next = nextFireAfter(job.schedule, now) ?? now;
		const updated = this.#store.update(job.id, j => ({
			...j,
			status: "active",
			nextFireAt: next.toISOString(),
		}));
		this.#changed();
		return updated;
	}

	cancel(id: string): ScheduledPromptJob | undefined {
		const job = this.#resolve(id);
		if (!job) return undefined;
		const updated = this.#store.update(job.id, j => ({
			...j,
			status: "cancelled",
			nextFireAt: undefined,
		}));
		this.#changed();
		return updated;
	}

	/** Cancel every live job of this session; returns how many there were. */
	cancelAll(): number {
		const jobs = this.list();
		for (const job of jobs) {
			this.#store.update(job.id, j => ({ ...j, status: "cancelled", nextFireAt: undefined }));
		}
		if (jobs.length > 0) this.#changed();
		return jobs.length;
	}

	/** Resolve a job by exact id or unambiguous id prefix among live jobs; a leading `#` is ignored. */
	#resolve(id: string): ScheduledPromptJob | undefined {
		const wanted = id.trim().replace(/^#/, "");
		if (!wanted) return undefined;
		const jobs = this.list();
		const exact = jobs.find(job => job.id === wanted);
		if (exact) return exact;
		const prefixed = jobs.filter(job => job.id.startsWith(wanted));
		return prefixed.length === 1 ? prefixed[0] : undefined;
	}

	#now(): Date {
		return this.#host.now?.() ?? new Date();
	}

	#changed(): void {
		this.#live = undefined;
		this.#arm();
		for (const listener of this.#listeners) listener();
	}

	#arm(): void {
		this.#cancelTimer?.();
		this.#cancelTimer = undefined;
		if (this.#stopped || this.#firing || this.#host.isDisposed()) return;
		const next = this.#store.nextFireAt(this.#host.sessionId());
		if (!next) return;
		const now = this.#now().getTime();
		const delay = Math.min(Math.max(0, next.getTime() - now, this.#retryAt - now), MAX_TIMEOUT_MS);
		this.#cancelTimer = (this.#host.setTimer ?? systemSetTimer)(() => {
			this.#cancelTimer = undefined;
			void this.#fireDue();
		}, delay);
	}

	async #fireDue(): Promise<void> {
		if (this.#firing || this.#stopped || this.#host.isDisposed()) return;
		if (!this.#host.enabled()) {
			// Master switch off: keep jobs intact but re-check once a minute
			// instead of hot-looping on the still-due timer.
			this.#retryAt = this.#now().getTime() + ONE_MINUTE_MS;
			this.#arm();
			return;
		}
		this.#firing = true;
		const generation = this.#generation;
		const sessionId = this.#host.sessionId();
		let changed = false;
		try {
			const now = this.#now();
			// Pre-claim snapshots, so a job the busy session hands back is restored unfired.
			const before = new Map(this.#store.listForSession(sessionId).map(job => [job.id, job]));
			const claimed = this.#store.claimDue(sessionId, now);
			changed = claimed.length > 0;
			// Deliver the soonest-due first (ISO times compare as strings); the sort is stable for ties.
			if (claimed.length > 1) {
				claimed.sort((a, b) =>
					(before.get(a.id)?.nextFireAt ?? "").localeCompare(before.get(b.id)?.nextFireAt ?? ""),
				);
			}
			this.#retryAt = 0;
			for (const [i, job] of claimed.entries()) {
				let delivery: ScheduledPromptDelivery | undefined;
				try {
					delivery = await this.#host.deliver(job, buildScheduledPromptText(job), job.deliveryMode);
				} catch (error) {
					const message = error instanceof Error ? error.message : String(error);
					this.#store.update(job.id, j => ({ ...j, lastError: message }));
					this.#host.onError?.(job, error);
				}
				if (generation !== this.#generation) {
					// The session changed under the delivery: the rest stay due for when the old session is back.
					for (const unsent of claimed.slice(i + 1)) this.#unclaim(unsent, before.get(unsent.id));
					return;
				}
				if (delivery === "busy") {
					for (const unsent of claimed.slice(i)) this.#unclaim(unsent, before.get(unsent.id));
					this.#retryAt = this.#now().getTime() + BUSY_RETRY_MS;
					break;
				}
			}
		} finally {
			this.#firing = false;
			if (changed && generation === this.#generation) this.#changed();
			else this.#arm();
		}
	}

	/** Undo a claim the session could not take; a job cancelled or paused meanwhile stays so. */
	#unclaim(job: ScheduledPromptJob, previous: ScheduledPromptJob | undefined): void {
		if (!previous) return;
		this.#store.update(job.id, current =>
			current.status === "cancelled" || current.status === "paused"
				? current
				: {
						...current,
						status: previous.status,
						nextFireAt: previous.nextFireAt,
						lastFiredAt: previous.lastFiredAt,
						runCount: previous.runCount,
					},
		);
	}
}

/**
 * The text a due job sends. A `/schedule` prompt is the user's own words and goes
 * verbatim; a heartbeat is wrapped so the model knows the turn is machine-initiated.
 */
export function buildScheduledPromptText(job: ScheduledPromptJob): string {
	if (job.origin === "schedule") return job.prompt;
	const name = job.label ?? job.id;
	return `[Scheduled prompt "${name}" (${job.schedule.expression}) fired. This is an automated heartbeat, not a live user message; there may be nobody watching. Act on the instruction below, then end your turn.]\n${job.prompt}`;
}

// ─── `/schedule` arguments ──────────────────────────────────────────────────

export type ScheduleCommand =
	| { readonly kind: "list" }
	| { readonly kind: "cancel"; readonly target: string }
	| { readonly kind: "add"; readonly when: string; readonly text: string };

/** `/schedule [list | cancel <id|all> | <when> <prompt…>]`; the prompt may span lines. */
export function parseScheduleCommand(args: string): ScheduleCommand {
	const trimmed = args.trim();
	const split = trimmed.search(/\s/);
	const head = split === -1 ? trimmed : trimmed.slice(0, split);
	const rest = split === -1 ? "" : trimmed.slice(split).trim();
	if (!head || head.toLowerCase() === "list") return { kind: "list" };
	if (head.toLowerCase() === "cancel") return { kind: "cancel", target: rest };
	return { kind: "add", when: head, text: rest };
}

const DURATION = /^(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$/i;
const CLOCK = /^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$/i;

/** Why a `when` cannot be resolved, worded for the user. */
export type ScheduleWhenError =
	| { readonly kind: "invalid"; readonly message: string }
	| { readonly kind: "unknown-reset"; readonly message: string };

/**
 * Resolve `/schedule`'s `when` to an epoch ms: a duration (`2h30m`, `45m`, `1d`), a local clock
 * time (`14:05`, `9pm`, `7:30am`; its next occurrence), or `reset`/`limit` — when the current
 * provider's rate-limit window resets, plus {@link RESET_GRACE_MS}. `resetAt` is only consulted
 * for `reset`/`limit`.
 */
export async function resolveScheduleWhen(
	when: string,
	nowMs: number,
	resetAt: () => Promise<number | undefined>,
): Promise<{ dueAt: number } | ScheduleWhenError> {
	const token = when.trim().toLowerCase();
	if (token === "reset" || token === "limit") {
		const at = await resetAt();
		if (at === undefined || at <= nowMs) {
			return {
				kind: "unknown-reset",
				message:
					"oms does not know when the current provider's rate limit resets. Use a duration (2h30m) or a clock time (14:05).",
			};
		}
		return { dueAt: at + RESET_GRACE_MS };
	}
	const duration = DURATION.exec(token);
	if (duration && token.length > 0) {
		const [, d, h, m, s] = duration;
		const ms =
			Number(d ?? 0) * 86_400_000 + Number(h ?? 0) * 3_600_000 + Number(m ?? 0) * 60_000 + Number(s ?? 0) * 1_000;
		if (ms > 0) return { dueAt: nowMs + ms };
		return { kind: "invalid", message: "A duration must be longer than zero." };
	}
	const clock = CLOCK.exec(token);
	// A bare number is neither a duration nor a time: `/schedule 5 …` is ambiguous.
	if (clock && (clock[2] !== undefined || clock[3] !== undefined)) {
		let hour = Number(clock[1]);
		const minute = Number(clock[2] ?? 0);
		const meridiem = clock[3];
		if (meridiem) {
			if (hour < 1 || hour > 12) return invalidTime(when);
			hour = (hour % 12) + (meridiem === "pm" ? 12 : 0);
		}
		if (hour > 23 || minute > 59) return invalidTime(when);
		const at = new Date(nowMs);
		at.setHours(hour, minute, 0, 0);
		if (at.getTime() <= nowMs) {
			// Next day's date first, then the time: a DST change keeps the wall-clock time.
			at.setDate(at.getDate() + 1);
			at.setHours(hour, minute, 0, 0);
		}
		return { dueAt: at.getTime() };
	}
	return {
		kind: "invalid",
		message: `Unknown time "${sanitizeText(when)}". Use a duration (2h30m), a clock time (14:05) or reset.`,
	};
}

function invalidTime(when: string): ScheduleWhenError {
	return { kind: "invalid", message: `"${sanitizeText(when)}" is not a valid clock time.` };
}

// ─── Rate-limit reset ───────────────────────────────────────────────────────

/**
 * When the active account can send again. Known blocks (provider headers, a usage-limit error's
 * retry hint) and exhausted usage windows all have to lift, so the latest of them wins; with
 * nothing exhausted it is the soonest window reset (the 5-hour window's, usually).
 */
export function resolveRateLimitResetAt(input: {
	readonly nowMs: number;
	readonly blockedUntil: readonly (number | undefined)[];
	readonly limits: readonly UsageLimit[];
}): number | undefined {
	const { nowMs } = input;
	let blocked: number | undefined;
	for (const at of input.blockedUntil) {
		if (at !== undefined && at > nowMs && (blocked === undefined || at > blocked)) blocked = at;
	}
	let soonest: number | undefined;
	for (const limit of input.limits) {
		const at = limit.window?.resetsAt;
		if (at === undefined || !Number.isFinite(at) || at <= nowMs) continue;
		const exhausted = limit.status === "exhausted" || (resolveUsedFraction(limit) ?? 0) >= 1;
		if (exhausted) {
			if (blocked === undefined || at > blocked) blocked = at;
		} else if (soonest === undefined || at < soonest) {
			soonest = at;
		}
	}
	return blocked ?? soonest;
}

// ─── Display ────────────────────────────────────────────────────────────────

function countdown(ms: number): string {
	// Whole minutes above one, whole seconds below: the status refreshes on those edges.
	return ms >= 60_000 ? formatDuration(Math.ceil(ms / 60_000) * 60_000) : `${Math.ceil(ms / 1_000)}s`;
}

function clockLabel(dueAt: number, nowMs: number): string {
	return formatSlowModeResetClock(Math.round(dueAt / 1000), nowMs);
}

/** Due time (epoch ms) of a job that will fire; undefined for paused or finished jobs. */
function dueAtOf(job: ScheduledPromptJob): number | undefined {
	if (job.status !== "active" || job.nextFireAt === undefined) return undefined;
	const at = Date.parse(job.nextFireAt);
	return Number.isFinite(at) ? at : undefined;
}

/** The soonest job that will fire among `jobs` (soonest first), and how many will fire. */
function nextDue(jobs: readonly ScheduledPromptJob[]): { dueAt: number; count: number } | undefined {
	let dueAt: number | undefined;
	let count = 0;
	for (const job of jobs) {
		const at = dueAtOf(job);
		if (at === undefined) continue;
		count++;
		if (dueAt === undefined || at < dueAt) dueAt = at;
	}
	return dueAt === undefined ? undefined : { dueAt, count };
}

function whenLabel(dueAt: number, nowMs: number): string {
	const remaining = dueAt - nowMs;
	return remaining > 0 ? `${clockLabel(dueAt, nowMs)} (in ${countdown(remaining)})` : "sending";
}

/** One status-line row for the jobs that will fire, or undefined when there are none. */
export function formatScheduledStatus(jobs: readonly ScheduledPromptJob[], nowMs: number): string | undefined {
	const next = nextDue(jobs);
	if (!next) return undefined;
	const when = whenLabel(next.dueAt, nowMs);
	return next.count === 1 ? `scheduled ${when}` : `${next.count} scheduled · next ${when}`;
}

/** Delay until {@link formatScheduledStatus} reads differently. */
export function scheduledStatusRefreshMs(jobs: readonly ScheduledPromptJob[], nowMs: number): number | undefined {
	const next = nextDue(jobs);
	if (!next) return undefined;
	const remaining = next.dueAt - nowMs;
	if (remaining <= 0) return undefined;
	const unit = remaining > 60_000 ? 60_000 : 1_000;
	return remaining % unit || unit;
}

/** `/schedule`'s listing: every live job of the session, `/heartbeat` ones included. */
export function formatScheduledList(jobs: readonly ScheduledPromptJob[], nowMs: number): string {
	if (jobs.length === 0) {
		return "No scheduled prompts. Schedule one with /schedule <2h30m|14:05|reset> <prompt>, or a recurring one with /heartbeat <interval|cron> <prompt>.";
	}
	const rows = jobs.map(job => {
		const dueAt = dueAtOf(job);
		const when = dueAt === undefined ? job.status : whenLabel(dueAt, nowMs);
		const recurring = job.schedule.kind === "once" ? "" : `  [${job.schedule.expression}]`;
		const preview = truncateToWidth(singleLine(sanitizeText(job.prompt)).trim(), TRUNCATE_LENGTHS.CONTENT);
		return `${job.id}  ${when}${recurring}  ${preview}`;
	});
	return [...rows, "", "Cancel one with /schedule cancel <id>, or all with /schedule cancel all."].join("\n");
}

/** Confirmation after `/schedule <when> <prompt>`. */
export function formatScheduledConfirmation(job: ScheduledPromptJob, nowMs: number): string {
	const dueAt = dueAtOf(job) ?? nowMs;
	return `Scheduled prompt ${job.id} for ${clockLabel(dueAt, nowMs)} (in ${countdown(dueAt - nowMs)}).`;
}
