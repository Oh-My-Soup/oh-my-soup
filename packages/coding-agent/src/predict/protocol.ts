/**
 * Wire contracts for text prediction.
 *
 * Clients use the worker-thread host: one thread per agent directory serves
 * word completion to every oms process over newline-delimited JSON on
 * {@link textPredictEndpoint}. Each request carries a numeric `id` echoed by
 * its response; responses may arrive out of order.
 *
 * The daemon's `predict` module (`daemon/modules/predict.ts`) speaks the
 * `call("predict", method, params, { unit })` contract below; no client uses it.
 */
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { ipcEndpoint, type PredictedWord } from "@oh-my-soup/pi-natives";
import { getGlobalDaemonRuntimeDir } from "@oh-my-soup/pi-utils";

/** Daemon module kind and `call` module name. */
export const TEXT_PREDICT_KIND = "predict";

/** Engines the host can open (`TextPredictor` methods); clients resolve `auto` before asking. */
export type TextPredictMethod = "ngram" | "smollm" | "apple";

/** Every engine, for per-method parameters. */
export const TEXT_PREDICT_METHODS: readonly TextPredictMethod[] = ["ngram", "smollm", "apple"];

/**
 * Key for one agent directory. Different agent directories (profiles, tests)
 * get separate hosts because history and learned state are per agent dir.
 */
export function textPredictKey(agentDir: string): string {
	return Bun.hash.wyhash(path.resolve(agentDir)).toString(16).padStart(16, "0").slice(0, 12);
}

/** Keep the existing address so sessions on different versions can hand off learned state. */
export async function textPredictEndpoint(agentDir: string): Promise<string> {
	const runtimeDir = getGlobalDaemonRuntimeDir("text-predict");
	await fs.mkdir(runtimeDir, { recursive: true, mode: 0o700 });
	return ipcEndpoint(await fs.realpath(runtimeDir), `text-predict-${textPredictKey(agentDir)}`);
}

/** Client → worker-thread request. */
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
	/** Persist and exit (a client found a host from an older oms version). */
	| { id: number; op: "shutdown" };

/** Worker-thread → client response. */
export type TextPredictResponse =
	| { id: number; ok: true; op: "ping"; version: string; pid: number; engines: TextPredictMethod[] }
	| { id: number; ok: true; op: "complete"; suggestion: PredictedWord | null }
	| { id: number; ok: true; op: "feedback" | "shutdown" }
	| { id: number; ok: true; op: "sync"; ingested: number }
	| { id: number; ok: false; error: string };

/**
 * Daemon `predict` module `open` params. Paths are resolved by the opening
 * client: the daemon's own environment belongs to whichever client started it.
 */
export interface TextPredictOpenParams {
	agentDir: string;
	/** `history.db` whose prompts the learning engines ingest. */
	historyDbPath: string;
	/** SmolLM weights directory. */
	modelDir: string;
	/** Persisted learned state per engine. */
	stateDirs: Record<TextPredictMethod, string>;
}

/** `call` methods and their params/results. */
export interface TextPredictCalls {
	complete: {
		params: { method: TextPredictMethod; before: string; prefix: string };
		result: PredictedWord | null;
	};
	feedback: {
		params: { method: TextPredictMethod; before: string; prefix: string; suggestion: string; accepted: boolean };
		result: null;
	};
	/** Ingest history rows newer than each open engine's cursor. */
	sync: { params: Record<string, never>; result: { ingested: number } };
}

export type TextPredictCallMethod = keyof TextPredictCalls;

/**
 * What every `call` resolves to. Engine and request failures come back as
 * `{ ok: false }`, so a rejected `call` only ever means the transport or the
 * unit is gone.
 */
export type TextPredictReply<R> = { ok: true; value: R } | { ok: false; error: string };
