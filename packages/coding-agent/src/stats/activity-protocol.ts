import type { DailyActivityPoint } from "@oh-my-soup/oms-stats/shared-types";

export { STATS_ACTIVITY_WORKER_ARG } from "../cli/worker-selectors";

/** A thread handles one load (optionally cancelled) or one distribution smoke ping. */
export type StatsActivityWorkerInbound = { type: "load" } | { type: "cancel" } | { type: "ping" };

export type StatsActivityWorkerOutbound =
	| { type: "pong" }
	| { type: "activity"; points: DailyActivityPoint[] }
	| { type: "done" }
	| { type: "error"; error: string };
