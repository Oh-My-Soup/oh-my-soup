/** The Slang thread and isolated CPU subprocess share the model request protocol. */

/**
 * Hidden subcommand on the main CLI that boots the isolated CPU embeddings
 * subprocess. Kept in sync with the dispatch in `cli.ts`.
 */
export const MNEMOPI_EMBED_WORKER_ARG = "__oms_worker_mnemopi_embed";
/** Env var overriding the per-model worker's idle window (milliseconds); for tests. */
export const MNEMOPI_EMBED_IDLE_MS_ENV = "OMS_MNEMOPI_EMBED_IDLE_MS";

/** Local embedding model ID (e.g. `fast-bge-base-en-v1.5`). */
export type MnemopiEmbedModelId = string;

export type MnemopiEmbedWorkerInbound =
	| { type: "ping"; id: string }
	| { type: "init"; id: string; model: MnemopiEmbedModelId; cacheDir?: string }
	// A cached wrapper can outlive its worker after shutdown, idle eviction or a timeout.
	| { type: "embed"; id: string; model: MnemopiEmbedModelId; cacheDir?: string; texts: string[]; batchSize?: number };

export type MnemopiEmbedWorkerOutbound =
	| { type: "pong"; id: string }
	| { type: "ready"; id: string }
	| { type: "vectors"; id: string; vectors: number[][] }
	| { type: "error"; id: string; error: string; gpuUnavailable?: boolean }
	| { type: "log"; level: "debug" | "warn" | "error"; msg: string; meta?: Record<string, unknown> };

/** Bound at spawn by the parent. A transport-only probe needs no installed SDK. */
export interface SlangWorkerData {
	library: string | undefined;
}

export type SlangWorkerInbound = MnemopiEmbedWorkerInbound | { type: "shutdown"; id: string };
export type SlangWorkerOutbound =
	| MnemopiEmbedWorkerOutbound
	| { type: "initializing"; id: string }
	| { type: "stopped"; id: string };

export interface MnemopiEmbedTransport {
	send(message: MnemopiEmbedWorkerOutbound): void;
	onMessage(handler: (message: MnemopiEmbedWorkerInbound) => void): () => void;
}
