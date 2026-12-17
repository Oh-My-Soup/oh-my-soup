import { parentPort } from "node:worker_threads";
import { syncAllSessions } from "@oh-my-soup/oms-stats/aggregator";
import { closeDb, getDailyActivity, readDailyActivity } from "@oh-my-soup/oms-stats/db";
import type { DailyActivityPoint } from "@oh-my-soup/oms-stats/shared-types";
import { computeWrappedReport } from "@oh-my-soup/oms-stats/wrapped";
import { consumeWorkerInbox } from "@oh-my-soup/pi-utils/worker-host";
import type { StatsActivityWorkerInbound, StatsActivityWorkerOutbound } from "./activity-protocol";

type Send = (message: StatsActivityWorkerOutbound) => void;

/**
 * The stored rows, read through a connection that never writes so another
 * process mid-write cannot hold back or fail the heatmap. Null when nothing is
 * readable yet (no database, or a read that fails on a schema this build does
 * not know); the sync's own open migrates it before the paint that follows.
 */
function readStoredActivity(send: Send): DailyActivityPoint[] | null {
	try {
		return readDailyActivity();
	} catch (error) {
		send({
			type: "log",
			level: "debug",
			msg: "stats activity cached paint skipped",
			meta: { error: error instanceof Error ? error.message : String(error) },
		});
		return null;
	}
}

async function loadActivity(signal: AbortSignal, send: Send): Promise<void> {
	const cached = readStoredActivity(send);
	signal.throwIfAborted();
	if (cached) send({ type: "activity", points: cached });
	await syncAllSessions({ signal });
	signal.throwIfAborted();
	send({ type: "activity", points: await getDailyActivity() });
}

async function loadWrapped(year: number, signal: AbortSignal, send: Send): Promise<void> {
	await syncAllSessions({ signal });
	signal.throwIfAborted();
	send({ type: "wrapped", report: await computeWrappedReport(year) });
}

/**
 * Keep synchronous SQLite queries off the TUI thread, including the initial cached read.
 * Serves the `/usage` heatmap load and the Wrapped recap.
 */
export function startStatsActivityThread(): void {
	if (!parentPort) throw new Error("stats activity worker: missing parentPort");
	const port = parentPort;
	const controller = new AbortController();
	const send: Send = message => port.postMessage(message);
	const handle = async (raw: unknown): Promise<void> => {
		const message = raw as StatsActivityWorkerInbound;
		if (message.type === "cancel") {
			controller.abort();
			return;
		}
		try {
			try {
				if (message.type === "load") await loadActivity(controller.signal, send);
				else await loadWrapped(message.year, controller.signal, send);
			} finally {
				closeDb();
			}
			send({ type: "done" });
		} catch (error) {
			const { signal } = controller;
			if (signal.aborted && (error === signal.reason || (error instanceof Error && error.name === "AbortError"))) {
				send({ type: "done" });
			} else {
				send({ type: "error", error: error instanceof Error ? error.message : String(error) });
			}
		} finally {
			port.close();
		}
	};
	const inbox = consumeWorkerInbox();
	if (inbox) inbox.bind(message => void handle(message));
	else port.on("message", message => void handle(message));
}
