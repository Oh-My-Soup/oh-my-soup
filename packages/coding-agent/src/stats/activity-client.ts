import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import type { DailyActivityPoint, WrappedReport } from "@oh-my-soup/oms-stats/shared-types";
import { TempDir } from "@oh-my-soup/pi-utils/temp";
import { workerHostEntry } from "@oh-my-soup/pi-utils/worker-host";
import { CURRENT_SESSION_VERSION, type ModelUsageEntry, type SessionHeader } from "../session/session-entries";
import { logWorkerMessage } from "../subprocess/worker-client";
import {
	STATS_ACTIVITY_WORKER_ARG,
	type StatsActivityWorkerInbound,
	type StatsActivityWorkerOutbound,
} from "./activity-protocol";

const SMOKE_TEST_TIMEOUT_MS = 30_000;

type StatsActivityWorkerResult = Extract<StatsActivityWorkerOutbound, { type: "activity" | "wrapped" }>;

interface StatsWorkerOptions {
	/** Asks the worker to stop; the request then resolves once the worker has unwound. Results after it are dropped. */
	signal?: AbortSignal;
	/** Environment for the worker thread instead of the process's. */
	env?: Record<string, string>;
	/** Reject and terminate the worker when it has not finished by then. */
	deadlineMs?: number;
}

/**
 * Send one request to a fresh stats worker thread. `onResult` receives each result the
 * worker posts; the promise resolves on the worker's `done` and rejects when the worker
 * cannot start, fails, or dies, or when `onResult` throws.
 */
async function runStatsWorker(
	request: Exclude<StatsActivityWorkerInbound, { type: "cancel" }>,
	onResult: (message: StatsActivityWorkerResult) => void,
	{ signal, env, deadlineMs }: StatsWorkerOptions = {},
): Promise<void> {
	if (signal?.aborted) return;
	const hostEntry = workerHostEntry();
	const worker = hostEntry
		? new Worker(hostEntry, { type: "module", argv: [STATS_ACTIVITY_WORKER_ARG], env })
		: new Worker(new URL("./activity-worker-entry.ts", import.meta.url).href, { type: "module", env });
	const { promise, resolve, reject } = Promise.withResolvers<void>();
	// A thread shares the process's native locks. Wait for the worker to unwind
	// its sync and close SQLite before terminating, even if rendering failed.
	const cancel = (): void => worker.postMessage({ type: "cancel" } satisfies StatsActivityWorkerInbound);
	let resultFailure: { error: unknown } | undefined;
	worker.onmessage = (event: MessageEvent<StatsActivityWorkerOutbound>) => {
		const message = event.data;
		if (message.type === "error") {
			reject(new Error(message.error));
		} else if (message.type === "log") {
			logWorkerMessage(message);
		} else if (message.type === "done") {
			if (resultFailure) reject(resultFailure.error);
			else resolve();
		} else if (!signal?.aborted && !resultFailure) {
			try {
				onResult(message);
			} catch (error) {
				resultFailure = { error };
				cancel();
			}
		}
	};
	worker.onerror = (event: ErrorEvent) => {
		reject(event.error instanceof Error ? event.error : new Error(event.message || "stats activity worker failed"));
	};
	const onClose = (): void => reject(new Error("stats activity worker exited before replying"));
	worker.addEventListener("close", onClose);
	signal?.addEventListener("abort", cancel, { once: true });
	let timer: NodeJS.Timeout | undefined;
	try {
		if (deadlineMs !== undefined) {
			timer = setTimeout(
				() => reject(new Error(`stats activity worker did not finish within ${deadlineMs}ms`)),
				deadlineMs,
			);
		}
		worker.postMessage(request satisfies StatsActivityWorkerInbound);
		await promise;
	} finally {
		clearTimeout(timer);
		signal?.removeEventListener("abort", cancel);
		worker.removeEventListener("close", onClose);
		worker.terminate();
	}
}

function loadActivity(push: (points: DailyActivityPoint[]) => void, options?: StatsWorkerOptions): Promise<void> {
	return runStatsWorker(
		{ type: "load" },
		message => {
			if (message.type === "activity") push(message.points);
		},
		options,
	);
}

/** Stream the cached `/usage` heatmap, then refresh it after incremental session sync. */
export function loadDailyActivity(push: (points: DailyActivityPoint[]) => void, signal?: AbortSignal): Promise<void> {
	return loadActivity(push, { signal });
}

/**
 * Sync sessions, then compute the Wrapped recap for `year` on a one-shot worker thread.
 * Resolves null when the year has no prompts or `signal` aborts (once the worker has
 * unwound its sync); rejects when the worker cannot start, fails, or dies.
 */
export async function loadWrappedReport(year: number, signal?: AbortSignal): Promise<WrappedReport | null> {
	let report: WrappedReport | null = null;
	await runStatsWorker(
		{ type: "wrapped", year },
		message => {
			if (message.type === "wrapped") report = message.report;
		},
		{ signal },
	);
	return report;
}

/** `oms --smoke-test` probe: sync a fresh transcript and check the resulting heatmap. */
export async function smokeTestStatsActivityWorker({
	timeoutMs = SMOKE_TEST_TIMEOUT_MS,
}: {
	timeoutMs?: number;
} = {}): Promise<void> {
	// Bun's os.homedir() can ignore a worker's HOME override. Use a private
	// config root relative to the real home, not the user's profile or stats DB.
	const home = os.homedir();
	await fs.mkdir(home, { recursive: true });
	await using temp = await TempDir.create(path.join(home, ".oms-activity-smoke-"));
	const timestamp = new Date().toISOString();
	const header: SessionHeader = {
		type: "session",
		version: CURRENT_SESSION_VERSION,
		id: Bun.randomUUIDv7(),
		timestamp,
		cwd: temp.path(),
	};
	const usage: ModelUsageEntry = {
		type: "model_usage",
		id: "00000001",
		parentId: null,
		timestamp,
		purpose: "title",
		api: "openai-responses",
		provider: "openai",
		model: "gpt-5",
		stopReason: "stop",
		usage: {
			input: 1,
			output: 1,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 2,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
	};
	// A new transcript forces Linux/Windows to spawn the nested sync worker;
	// an empty or already synced directory would never exercise that path.
	await Bun.write(
		temp.join("agent", "sessions", "fixture", `${header.id}.jsonl`),
		`${JSON.stringify(header)}\n${JSON.stringify(usage)}\n`,
	);

	let requests = 0;
	await loadActivity(
		points => {
			requests = points.reduce((sum, point) => sum + point.requests, 0);
		},
		{ env: { HOME: home, USERPROFILE: home, PI_CONFIG_DIR: path.basename(temp.path()) }, deadlineMs: timeoutMs },
	);
	if (requests !== 1) throw new Error(`stats activity worker reported ${requests} requests for one fixture request`);
}
