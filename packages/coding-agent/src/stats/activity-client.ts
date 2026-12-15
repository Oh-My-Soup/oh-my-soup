import type { DailyActivityPoint } from "@oh-my-soup/oms-stats/shared-types";
import { workerHostEntry } from "@oh-my-soup/pi-utils/worker-host";
import { SMOKE_TEST_TIMEOUT_MS } from "../subprocess/worker-client";
import {
	STATS_ACTIVITY_WORKER_ARG,
	type StatsActivityWorkerInbound,
	type StatsActivityWorkerOutbound,
} from "./activity-protocol";

type ActivityTask = { push: (points: DailyActivityPoint[]) => void; signal?: AbortSignal } | { timeoutMs: number };

async function runActivityWorker(task: ActivityTask): Promise<void> {
	const signal = "push" in task ? task.signal : undefined;
	if (signal?.aborted) return;
	const hostEntry = workerHostEntry();
	const worker = hostEntry
		? new Worker(hostEntry, { type: "module", argv: [STATS_ACTIVITY_WORKER_ARG] })
		: new Worker(new URL("./activity-worker-entry.ts", import.meta.url).href, { type: "module" });
	const { promise, resolve, reject } = Promise.withResolvers<void>();
	// A thread shares the process's native locks. Wait for the worker to unwind
	// its sync and close SQLite before terminating, even if rendering failed.
	const cancel = (): void => worker.postMessage({ type: "cancel" } satisfies StatsActivityWorkerInbound);
	let renderFailure: { error: unknown } | undefined;
	worker.onmessage = (event: MessageEvent<StatsActivityWorkerOutbound>) => {
		const message = event.data;
		if (message.type === "error") {
			reject(new Error(message.error));
		} else if ("timeoutMs" in task) {
			if (message.type === "pong") resolve();
			else reject(new Error(`stats activity worker: expected pong, got ${message.type}`));
		} else if (message.type === "done") {
			if (renderFailure) reject(renderFailure.error);
			else resolve();
		} else if (message.type === "activity" && !signal?.aborted && !renderFailure) {
			try {
				task.push(message.points);
			} catch (error) {
				renderFailure = { error };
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
		if ("timeoutMs" in task) {
			timer = setTimeout(
				() => reject(new Error(`stats activity worker did not pong within ${task.timeoutMs}ms`)),
				task.timeoutMs,
			);
			worker.postMessage({ type: "ping" } satisfies StatsActivityWorkerInbound);
		} else {
			worker.postMessage({ type: "load" } satisfies StatsActivityWorkerInbound);
		}
		await promise;
	} finally {
		clearTimeout(timer);
		signal?.removeEventListener("abort", cancel);
		worker.removeEventListener("close", onClose);
		worker.terminate();
	}
}

/** Stream the cached `/usage` heatmap, then refresh it after incremental session sync. */
export function loadDailyActivity(push: (points: DailyActivityPoint[]) => void, signal?: AbortSignal): Promise<void> {
	return runActivityWorker({ push, signal });
}

export function smokeTestStatsActivityWorker({
	timeoutMs = SMOKE_TEST_TIMEOUT_MS,
}: {
	timeoutMs?: number;
} = {}): Promise<void> {
	return runActivityWorker({ timeoutMs });
}
