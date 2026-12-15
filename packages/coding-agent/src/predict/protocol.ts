/**
 * One worker thread per agent directory serves word completion to every
 * oms process over newline-delimited JSON. Each request carries a numeric
 * `id` echoed by its response; responses may arrive out of order.
 */
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { ipcEndpoint, type PredictedWord } from "@oh-my-soup/pi-natives";
import { getGlobalDaemonRuntimeDir } from "@oh-my-soup/pi-utils";

/** Engines the daemon can open (`TextPredictor` methods); clients resolve `auto` before asking. */
export type TextPredictMethod = "ngram" | "smollm" | "apple";

/** Keep the existing address so sessions on different versions can hand off learned state. */
export async function textPredictEndpoint(agentDir: string): Promise<string> {
	const runtimeDir = getGlobalDaemonRuntimeDir("text-predict");
	await fs.mkdir(runtimeDir, { recursive: true, mode: 0o700 });
	const key = Bun.hash.wyhash(path.resolve(agentDir)).toString(16).padStart(16, "0").slice(0, 12);
	return ipcEndpoint(await fs.realpath(runtimeDir), `text-predict-${key}`);
}

/** Client → daemon request. */
export type TextPredictRequest =
	| { id: number; op: "ping" }
	| { id: number; op: "complete"; method: TextPredictMethod; before: string; prefix: string }
	| {
			id: number;
			op: "feedback";
			method: TextPredictMethod;
			before: string;
			prefix: string;
			suggestion: string;
			accepted: boolean;
	  }
	/** Ingest history rows newer than each open engine's cursor. */
	| { id: number; op: "sync" }
	/** Persist and exit (a client found a daemon from an older oms version). */
	| { id: number; op: "shutdown" };

/** Daemon → client response. */
export type TextPredictResponse =
	| { id: number; ok: true; op: "ping"; version: string; pid: number; engines: TextPredictMethod[] }
	| { id: number; ok: true; op: "complete"; suggestion: PredictedWord | null }
	| { id: number; ok: true; op: "feedback" | "shutdown" }
	| { id: number; ok: true; op: "sync"; ingested: number }
	| { id: number; ok: false; error: string };
