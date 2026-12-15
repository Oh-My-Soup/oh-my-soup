import { parentPort } from "node:worker_threads";
import { syncAllSessions } from "@oh-my-soup/oms-stats/aggregator";
import { closeDb, getDailyActivity } from "@oh-my-soup/oms-stats/db";
import { consumeWorkerInbox } from "@oh-my-soup/pi-utils/worker-host";
import type { StatsActivityWorkerInbound, StatsActivityWorkerOutbound } from "./activity-protocol";

async function loadActivity(signal: AbortSignal, send: (message: StatsActivityWorkerOutbound) => void): Promise<void> {
	try {
		const cached = await getDailyActivity();
		signal.throwIfAborted();
		send({ type: "activity", points: cached });
		await syncAllSessions({ signal });
		signal.throwIfAborted();
		send({ type: "activity", points: await getDailyActivity() });
	} finally {
		closeDb();
	}
}

/** Keep synchronous SQLite queries off the TUI thread, including the initial cached read. */
export function startStatsActivityThread(): void {
	if (!parentPort) throw new Error("stats activity worker: missing parentPort");
	const port = parentPort;
	const controller = new AbortController();
	const send = (message: StatsActivityWorkerOutbound): void => port.postMessage(message);
	const handle = async (raw: unknown): Promise<void> => {
		const message = raw as StatsActivityWorkerInbound;
		if (message.type === "cancel") {
			controller.abort();
			return;
		}
		try {
			if (message.type === "ping") send({ type: "pong" });
			else {
				await loadActivity(controller.signal, send);
				send({ type: "done" });
			}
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
