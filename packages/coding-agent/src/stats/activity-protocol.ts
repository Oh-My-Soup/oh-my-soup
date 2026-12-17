import type { DailyActivityPoint, WrappedReport } from "@oh-my-soup/oms-stats/shared-types";

export { STATS_ACTIVITY_WORKER_ARG } from "../cli/worker-selectors";

/**
 * A thread handles one request, optionally cancelled.
 * `load`: push cached activity, run an incremental session sync, push again, then `done`.
 * `wrapped`: run the incremental sync, reply `wrapped` with the year's report (null without prompts), then `done`.
 */
export type StatsActivityWorkerInbound = { type: "load" } | { type: "wrapped"; year: number } | { type: "cancel" };

export type StatsActivityWorkerLog = {
	type: "log";
	level: "debug" | "warn" | "error";
	msg: string;
	meta?: Record<string, unknown>;
};

export type StatsActivityWorkerOutbound =
	| { type: "activity"; points: DailyActivityPoint[] }
	| { type: "wrapped"; report: WrappedReport | null }
	| { type: "done" }
	| { type: "error"; error: string }
	| StatsActivityWorkerLog;
