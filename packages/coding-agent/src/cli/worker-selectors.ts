/**
 * Bootstrap-only worker selectors dispatched by the shared CLI entrypoint.
 *
 * Keep these strings independent of each worker's protocol module: the CLI must
 * recognize a worker before importing protocol/runtime graphs whose top-level
 * evaluation is unnecessary in an ordinary interactive process.
 */
/** Background self-update selector shared by the CLI dispatcher and `cli/auto-update.ts`. */
export const AUTO_UPDATE_WORKER_ARG = "__oms_worker_auto_update";
/** Blob-broker service thread selected by the CLI worker host. */
export const BLOB_BROKER_WORKER_ARG = "__oms_worker_blob_broker";
/** Computer-worker selector shared by the CLI dispatcher and worker launcher. */
export const COMPUTER_WORKER_ARG = "__oms_worker_computer";
/** Dedicated Slang encoder thread, with one model per worker. */
export const SLANG_EMBED_WORKER_ARG = "__oms_worker_slang_embed";
/** LSP-multiplexer service thread selected by the CLI worker host. */
export const LSP_MUX_WORKER_ARG = "__oms_worker_lsp_mux";
/** Parent-death watchdog thread selector shared by the CLI dispatcher and `startParentWatchdog`. */
export const PARENT_WATCHDOG_WORKER_ARG = "__oms_worker_parent_watchdog";
/** Subagent host worker selector shared by the CLI dispatcher and `SubagentWorker`. */
export const SUBAGENT_WORKER_ARG = "__oms_worker_subagent";
/** Activity-worker selector shared by the CLI dispatcher and worker launcher. */
export const STATS_ACTIVITY_WORKER_ARG = "__oms_worker_stats_activity";
/** Text-prediction service thread selected by the CLI worker host. */
export const TEXT_PREDICT_WORKER_ARG = "__oms_worker_text_predict";
/** Background judgment cache migration and compaction. */
export const JUDGMENT_CACHE_WORKER_ARG = "__oms_worker_judgment_cache";
/** Transcript-index worker selector shared by the CLI dispatcher and `transcript-index-client.ts`. */
export const TRANSCRIPT_INDEX_WORKER_ARG = "__oms_worker_transcript_index";
/** oms Wrapped's share GIF renderer, spawned by `wrapped/share.ts`. */
export const WRAPPED_GIF_WORKER_ARG = "__oms_worker_wrapped_gif";
/** Probe-only session ownership and move-control daemon bridge. */
export const SESSION_LEASE_WORKER_ARG = "__oms_worker_session_lease";
