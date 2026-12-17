/**
 * Contract: one scheduler serves `/heartbeat` and `/schedule`. Heartbeat schedules parse and recur from the
 * JSON store next to the session; `/schedule` resolves its time argument, and the session's scheduler sends
 * each prompt as a user turn once due (behind a running turn), keeps it across a reopen of the session file,
 * and never sends a cancelled one.
 */
import { afterEach, describe, expect, it, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { scheduler as eventLoop } from "node:timers/promises";
import type { UsageLimit } from "@oh-my-soup/pi-ai";
import type { MockResponse } from "@oh-my-soup/pi-ai/providers/mock";
import {
	BUSY_RETRY_MS,
	DEFAULT_MAX_SCHEDULED_PROMPT_JOBS,
	nextFireAfter,
	parseHeartbeatArgs,
	parseScheduledPromptSchedule,
	RESET_GRACE_MS,
	resolveRateLimitResetAt,
	resolveScheduleWhen,
	SCHEDULED_PROMPTS_FILENAME,
	type ScheduledPromptDelivery,
	type ScheduledPromptJob,
	ScheduledPromptScheduler,
	ScheduledPromptStore,
} from "@oh-my-soup/pi-coding-agent/session/scheduled-prompts";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import { createTestSession, disposeTestSessions } from "./helpers/t-agent-session-7";

const cleanup: string[] = [];

function makeStore(): { store: ScheduledPromptStore; file: string } {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oms-scheduled-prompts-"));
	cleanup.push(dir);
	const file = path.join(dir, SCHEDULED_PROMPTS_FILENAME);
	return { store: new ScheduledPromptStore(file), file };
}

afterEach(async () => {
	await disposeTestSessions();
	for (const dir of cleanup.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

const MIN = 60_000;
const HOUR = 60 * MIN;
const noReset = async (): Promise<number | undefined> => undefined;

describe("parseScheduledPromptSchedule", () => {
	const now = new Date("2026-08-08T12:00:00Z");

	test("parses interval shorthand with minimum bound", () => {
		const { schedule, nextFireAt } = parseScheduledPromptSchedule("every 5m", now);
		expect(schedule.kind).toBe("interval");
		expect(schedule.intervalMs).toBe(5 * 60_000);
		expect(nextFireAt.getTime()).toBe(now.getTime() + 5 * 60_000);
		expect(() => parseScheduledPromptSchedule("every 5s", now)).toThrow(/at least 10 seconds/);
	});

	test("parses one-shot 'in' and 'at' schedules", () => {
		const inParsed = parseScheduledPromptSchedule("in 2h", now);
		expect(inParsed.schedule.kind).toBe("once");
		expect(inParsed.nextFireAt.getTime()).toBe(now.getTime() + 2 * 60 * 60_000);

		const atParsed = parseScheduledPromptSchedule("at 2026-08-09T09:00:00Z", now);
		expect(atParsed.schedule.kind).toBe("once");
		expect(atParsed.nextFireAt.toISOString()).toBe("2026-08-09T09:00:00.000Z");
		expect(() => parseScheduledPromptSchedule("at 2020-01-01T00:00:00Z", now)).toThrow(/future/);
	});

	test("parses cron expressions and aliases", () => {
		const cron = parseScheduledPromptSchedule("30 9 * * *", now);
		expect(cron.schedule.kind).toBe("cron");
		expect(cron.nextFireAt.getMinutes()).toBe(30);
		expect(cron.nextFireAt.getHours()).toBe(9);
		expect(cron.nextFireAt.getTime()).toBeGreaterThan(now.getTime());

		const hourly = parseScheduledPromptSchedule("@hourly", now);
		expect(hourly.schedule.expression).toBe("0 * * * *");
		expect(hourly.nextFireAt.getMinutes()).toBe(0);
	});

	test("rejects garbage", () => {
		expect(() => parseScheduledPromptSchedule("whenever", now)).toThrow();
		expect(() => parseScheduledPromptSchedule("", now)).toThrow();
	});
});

describe("nextFireAfter", () => {
	const after = new Date("2026-08-08T12:34:00Z");

	test("once schedules never recur", () => {
		expect(nextFireAfter({ kind: "once", expression: "in 5m" }, after)).toBeUndefined();
	});

	test("interval schedules advance from the given time", () => {
		const next = nextFireAfter({ kind: "interval", expression: "every 5m", intervalMs: 300_000 }, after);
		expect(next?.getTime()).toBe(after.getTime() + 300_000);
	});

	test("cron schedules find the next matching minute strictly after", () => {
		const next = nextFireAfter({ kind: "cron", expression: "*/15 * * * *" }, after);
		expect(next).toBeDefined();
		expect(next!.getTime()).toBeGreaterThan(after.getTime());
		expect(next!.getMinutes() % 15).toBe(0);
	});
});

describe("parseHeartbeatArgs", () => {
	test("empty and 'status' report status", () => {
		expect(parseHeartbeatArgs("")).toEqual({ kind: "status" });
		expect(parseHeartbeatArgs("status")).toEqual({ kind: "status" });
	});

	test("bare interval shorthand becomes 'every N'", () => {
		const parsed = parseHeartbeatArgs("5m check CI");
		expect(parsed).toEqual({ kind: "set", scheduleText: "every 5m", prompt: "check CI" });
	});

	test("explicit every/in/at/cron schedules with delivery flags", () => {
		expect(parseHeartbeatArgs("every 10m poll the queue --steer")).toEqual({
			kind: "set",
			scheduleText: "every 10m",
			prompt: "poll the queue",
			deliveryMode: "steer",
		});
		expect(parseHeartbeatArgs("--follow-up in 1h remind me to stretch")).toEqual({
			kind: "set",
			scheduleText: "in 1h",
			prompt: "remind me to stretch",
			deliveryMode: "follow_up",
		});
		expect(parseHeartbeatArgs('"0 9 * * 1" weekly standup notes')).toEqual({
			kind: "set",
			scheduleText: "0 9 * * 1",
			prompt: "weekly standup notes",
		});
		expect(parseHeartbeatArgs("0 9 * * 1 weekly standup notes")).toEqual({
			kind: "set",
			scheduleText: "0 9 * * 1",
			prompt: "weekly standup notes",
		});
	});

	test("missing schedule or prompt is an error", () => {
		expect(() => parseHeartbeatArgs("check CI")).toThrow(/Usage/);
		expect(() => parseHeartbeatArgs("every 5m")).toThrow(/Usage/);
		expect(() => parseHeartbeatArgs("5m --deliver sideways x")).toThrow(/Delivery mode/);
	});
});

describe("ScheduledPromptStore", () => {
	test("round-trips jobs through the JSON file", () => {
		const { store, file } = makeStore();
		const job = store.create({
			sessionId: "s1",
			scheduleText: "every 5m",
			prompt: "check CI",
			label: "ci",
		});
		expect(fs.existsSync(file)).toBe(true);

		// A fresh store over the same file sees the identical job.
		const reloaded = new ScheduledPromptStore(file).listForSession("s1");
		expect(reloaded).toHaveLength(1);
		expect(reloaded[0]).toEqual(job);
		expect(reloaded[0]!.deliveryMode).toBe("follow_up");
		expect(new ScheduledPromptStore(file).listForSession("other")).toHaveLength(0);
	});

	test("update persists mutations", () => {
		const { store, file } = makeStore();
		const job = store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "x" });
		store.update(job.id, j => ({ ...j, status: "paused", nextFireAt: undefined }));
		const reloaded = new ScheduledPromptStore(file).listForSession("s1");
		expect(reloaded[0]!.status).toBe("paused");
		expect(reloaded[0]!.nextFireAt).toBeUndefined();
	});

	test("claimDue advances and persists before delivery (no duplicate fire after restart)", () => {
		const { store, file } = makeStore();
		const created = new Date("2026-08-08T12:00:00Z");
		const job = store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "x", now: created });

		const fireTime = new Date("2026-08-08T12:05:01Z");
		const claimed = store.claimDue("s1", fireTime);
		expect(claimed).toHaveLength(1);
		expect(claimed[0]!.id).toBe(job.id);
		expect(claimed[0]!.runCount).toBe(1);
		expect(claimed[0]!.lastFiredAt).toBe(fireTime.toISOString());

		// Simulated restart: the persisted job is already advanced, so nothing is due.
		const restarted = new ScheduledPromptStore(file);
		expect(restarted.claimDue("s1", fireTime)).toHaveLength(0);
		const next = restarted.nextFireAt("s1");
		expect(next?.getTime()).toBe(fireTime.getTime() + 5 * 60_000);
	});

	test("catch-up fires once late and never storms", () => {
		const { store } = makeStore();
		const created = new Date("2026-08-08T12:00:00Z");
		store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "x", now: created });

		// Process was down for an hour: 12 slots were missed.
		const wake = new Date("2026-08-08T13:00:00Z");
		const claimed = store.claimDue("s1", wake);
		expect(claimed).toHaveLength(1); // one late fire, not twelve

		// Next occurrence is computed from wake time, not from the missed slots.
		expect(store.nextFireAt("s1")?.getTime()).toBe(wake.getTime() + 5 * 60_000);
		expect(store.claimDue("s1", wake)).toHaveLength(0);
	});

	test("one-shot jobs complete after firing", () => {
		const { store } = makeStore();
		const created = new Date("2026-08-08T12:00:00Z");
		store.create({ sessionId: "s1", scheduleText: "in 10m", prompt: "x", now: created });

		const wake = new Date("2026-08-08T14:00:00Z");
		const claimed = store.claimDue("s1", wake);
		expect(claimed).toHaveLength(1);
		expect(claimed[0]!.status).toBe("completed");
		expect(store.nextFireAt("s1")).toBeUndefined();
		expect(store.claimDue("s1", wake)).toHaveLength(0);
	});

	test("paused and cancelled jobs never fire", () => {
		const { store } = makeStore();
		const created = new Date("2026-08-08T12:00:00Z");
		const a = store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "a", now: created });
		const b = store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "b", now: created });
		store.update(a.id, j => ({ ...j, status: "paused", nextFireAt: undefined }) as ScheduledPromptJob);
		store.update(b.id, j => ({ ...j, status: "cancelled", nextFireAt: undefined }) as ScheduledPromptJob);
		expect(store.claimDue("s1", new Date("2026-08-08T13:00:00Z"))).toHaveLength(0);
	});

	test("memory-only store works without a file path", () => {
		const store = new ScheduledPromptStore();
		const job = store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "x" });
		expect(store.listForSession("s1")).toHaveLength(1);
		expect(store.claimDue("s1", new Date(Date.now() + 6 * 60_000))).toHaveLength(1);
		expect(store.listForSession("s1")[0]!.runCount).toBe(1);
		expect(job.runCount).toBe(0); // snapshots are immutable
	});

	test("corrupt store file is treated as empty", () => {
		const { store, file } = makeStore();
		fs.mkdirSync(path.dirname(file), { recursive: true });
		fs.writeFileSync(file, "{not json", "utf8");
		expect(store.load()).toEqual([]);
		// And a create over the corrupt file recovers by rewriting it.
		store.create({ sessionId: "s1", scheduleText: "every 5m", prompt: "x" });
		expect(store.listForSession("s1")).toHaveLength(1);
	});
});

describe("resolveScheduleWhen", () => {
	const now = new Date(2026, 10, 30, 23, 50, 0, 0).getTime();

	it.each([
		{ when: "2h30m", dueAt: now + 2 * HOUR + 30 * MIN },
		{ when: "45m", dueAt: now + 45 * MIN },
		{ when: "1d2h", dueAt: now + 26 * HOUR },
		{ when: "23:55", dueAt: new Date(2026, 10, 30, 23, 55).getTime() },
		// Past today's time: the next occurrence is after midnight.
		{ when: "00:10", dueAt: new Date(2026, 11, 1, 0, 10).getTime() },
		{ when: "23:50", dueAt: new Date(2026, 11, 1, 23, 50).getTime() },
		{ when: "7:30am", dueAt: new Date(2026, 11, 1, 7, 30).getTime() },
		{ when: "12am", dueAt: new Date(2026, 11, 1, 0, 0).getTime() },
	])("$when resolves to its due time", async ({ when, dueAt }) => {
		expect(await resolveScheduleWhen(when, now, noReset)).toEqual({ dueAt });
	});

	it.each(["0m", "25:00", "13pm", "5", "soon"])("rejects %s", async when => {
		expect(await resolveScheduleWhen(when, now, noReset)).toMatchObject({ kind: "invalid" });
	});

	it("reset waits for the known reset time, plus a grace period", async () => {
		const resetAt = now + 3 * HOUR;
		expect(await resolveScheduleWhen("reset", now, async () => resetAt)).toEqual({
			dueAt: resetAt + RESET_GRACE_MS,
		});
		expect(await resolveScheduleWhen("limit", now, async () => resetAt)).toEqual({
			dueAt: resetAt + RESET_GRACE_MS,
		});
	});

	it("reset is refused when oms does not know the reset time", async () => {
		expect(await resolveScheduleWhen("reset", now, noReset)).toMatchObject({ kind: "unknown-reset" });
		// A reset already behind us is no answer either.
		expect(await resolveScheduleWhen("reset", now, async () => now - MIN)).toMatchObject({
			kind: "unknown-reset",
		});
	});
});

describe("resolveRateLimitResetAt", () => {
	const nowMs = 1_000_000_000;
	const limit = (windowId: string, usedFraction: number, resetsAt: number): UsageLimit => ({
		id: windowId,
		label: windowId,
		scope: { provider: "anthropic", windowId },
		window: { id: windowId, label: windowId, resetsAt },
		amount: { usedFraction, unit: "percent" },
	});

	it("waits for the latest of the exhausted windows and known blocks", () => {
		expect(
			resolveRateLimitResetAt({
				nowMs,
				blockedUntil: [nowMs + 2 * HOUR, undefined],
				limits: [limit("5h", 1, nowMs + HOUR), limit("7d", 1, nowMs + 50 * HOUR), limit("1h", 0.2, nowMs + MIN)],
			}),
		).toBe(nowMs + 50 * HOUR);
	});

	it("with nothing exhausted, is the soonest window reset", () => {
		expect(
			resolveRateLimitResetAt({
				nowMs,
				blockedUntil: [],
				limits: [limit("7d", 0.6, nowMs + 50 * HOUR), limit("5h", 0.4, nowMs + 2 * HOUR)],
			}),
		).toBe(nowMs + 2 * HOUR);
	});

	it("is unknown without blocks or future window resets", () => {
		expect(
			resolveRateLimitResetAt({ nowMs, blockedUntil: [nowMs - MIN], limits: [limit("5h", 1, nowMs - MIN)] }),
		).toBeUndefined();
	});
});

/** Scheduler over an empty session and a clock that moves only through `advance`. */
function fakeScheduler(deliver: (job: ScheduledPromptJob) => ScheduledPromptDelivery) {
	const sessionId = "schedule-session";
	let now = 0;
	const timers = new Set<{ at: number; fire: () => void }>();
	const delivered: string[] = [];
	const { file, store } = makeStore();
	const scheduler = new ScheduledPromptScheduler(store, {
		sessionId: () => sessionId,
		isDisposed: () => false,
		enabled: () => true,
		maxJobs: () => DEFAULT_MAX_SCHEDULED_PROMPT_JOBS,
		deliver: async (job, promptText) => {
			const outcome = deliver(job);
			if (outcome === "done") delivered.push(promptText);
			return outcome;
		},
		now: () => new Date(now),
		setTimer: (fire, delayMs) => {
			const timer = { at: now + delayMs, fire };
			timers.add(timer);
			return () => timers.delete(timer);
		},
	});
	const advance = async (ms: number): Promise<void> => {
		now += ms;
		for (const timer of [...timers].sort((a, b) => a.at - b.at)) {
			if (timer.at > now || !timers.delete(timer)) continue;
			timer.fire();
			for (let i = 0; i < 10; i++) await eventLoop.yield();
		}
	};
	/** Live jobs as a fresh store over the same file reads them. */
	const persisted = () => new ScheduledPromptStore(file).listForSession(sessionId);
	return { scheduler, delivered, advance, persisted };
}

describe("ScheduledPromptScheduler /schedule prompts", () => {
	it("sends each prompt verbatim once due, soonest first, and only once started", async () => {
		const { scheduler, delivered, advance, persisted } = fakeScheduler(() => "done");
		scheduler.add("later", 10 * MIN);
		scheduler.add("sooner", 5 * MIN);
		await advance(20 * MIN);
		expect(delivered).toEqual([]);

		scheduler.start();
		await advance(0);
		expect(delivered).toEqual(["sooner", "later"]);
		expect(scheduler.prompts).toEqual([]);
		expect(persisted()).toEqual([]);
	});

	it("waits for its due time", async () => {
		const { scheduler, delivered, advance } = fakeScheduler(() => "done");
		scheduler.start();
		scheduler.add("hello", 5 * MIN);
		await advance(5 * MIN - 1);
		expect(delivered).toEqual([]);
		await advance(1);
		expect(delivered).toEqual(["hello"]);
	});

	it("keeps a due prompt while the session is busy and offers it again", async () => {
		let busy = true;
		const { scheduler, delivered, advance } = fakeScheduler(() => (busy ? "busy" : "done"));
		scheduler.start();
		scheduler.add("hello", MIN);
		await advance(MIN);
		expect(delivered).toEqual([]);
		expect(scheduler.prompts.map(job => job.prompt)).toEqual(["hello"]);
		busy = false;
		await advance(BUSY_RETRY_MS);
		expect(delivered).toEqual(["hello"]);
	});

	it("never sends a cancelled prompt", async () => {
		const { scheduler, delivered, advance, persisted } = fakeScheduler(() => "done");
		scheduler.start();
		const cancelled = scheduler.add("cancel me", MIN);
		scheduler.add("keep me", 2 * MIN);
		expect(scheduler.cancel(cancelled.id)?.status).toBe("cancelled");
		expect(scheduler.cancel(cancelled.id)).toBeUndefined();
		expect(persisted().map(job => job.prompt)).toEqual(["keep me"]);
		await advance(2 * MIN);
		expect(delivered).toEqual(["keep me"]);
	});
});

describe("AgentSession scheduled prompts", () => {
	it("survive reopening the session file, and new ones get fresh ids", async () => {
		const first = createTestSession({ sessionManager: "persisted" });
		const dueAt = Date.now() + HOUR;
		const one = first.session.scheduledPrompts.add("one", dueAt);
		const two = first.session.scheduledPrompts.add("two", dueAt + MIN);
		expect(first.session.scheduledPrompts.cancel(one.id)?.status).toBe("cancelled");
		await first.sessionManager.flush();
		const file = first.sessionManager.getSessionFile();
		if (!file) throw new Error("Expected a session file");

		const reopened = await SessionManager.open(file);
		const second = createTestSession({ sessionManager: reopened });
		expect(
			second.session.scheduledPrompts.prompts.map(({ id, prompt, nextFireAt }) => ({ id, prompt, nextFireAt })),
		).toEqual([{ id: two.id, prompt: "two", nextFireAt: new Date(dueAt + MIN).toISOString() }]);
		const three = second.session.scheduledPrompts.add("three", dueAt);
		expect([one.id, two.id]).not.toContain(three.id);
	});

	it("queues a due prompt behind the running turn as the user's next turn", async () => {
		const reached = Promise.withResolvers<void>();
		const gate = Promise.withResolvers<void>();
		const held = async (): Promise<MockResponse> => {
			reached.resolve();
			await gate.promise;
			return { content: ["first answer"] };
		};
		const { session } = createTestSession({ responses: [held, { content: ["second answer"] }] });
		const running = session.prompt("first");
		await reached.promise;

		session.scheduledPrompts.add("scheduled hello", Date.now() - 1);
		session.scheduledPrompts.start();
		while (session.scheduledPrompts.prompts.length > 0) await eventLoop.yield();
		expect(session.getQueuedMessages().followUp).toEqual(["scheduled hello"]);

		gate.resolve();
		await running;
		while (session.isStreaming) await eventLoop.yield();
		const turns = session.messages
			.filter(message => message.role === "user" || message.role === "assistant")
			.map(message => {
				const content = message.content;
				return typeof content === "string"
					? content
					: content.map(part => ("text" in part ? part.text : "")).join("");
			});
		expect(turns).toEqual(["first", "first answer", "scheduled hello", "second answer"]);
	});
});
