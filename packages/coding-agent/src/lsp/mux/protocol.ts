/**
 * Cross-process contract for the project-wide LSP mux.
 *
 * One OMS worker thread per project assigns each concurrent link its own
 * language-server process, then retains idle processes briefly for reuse by
 * later links. The link speaks plain
 * Content-Length-framed LSP JSON-RPC after a one-request handshake
 * ({@link MUX_CONNECT_METHOD}); everything below is shared by the worker
 * entry (`server.ts`), the client connector (`daemon.ts`), and tests.
 */
import { stableStringifyJson } from "@oh-my-soup/pi-utils";

// =============================================================================
// Mux-private JSON-RPC methods
// =============================================================================

/**
 * First (and only pre-LSP) request on a fresh connection: binds the link to
 * an idle server instance or spawns one. Params: {@link MuxConnectParams},
 * result: {@link MuxConnectResult}. After the response the link carries
 * ordinary LSP traffic for that server.
 */
export const MUX_CONNECT_METHOD = "oms/muxConnect";

/**
 * Liveness probe answered with {@link MUX_PING_RESULT} without binding the
 * link to a server. Used to discover peers and verify worker startup.
 */
export const MUX_PING_METHOD = "oms/muxPing";
export const MUX_PING_RESULT = "pong";

/**
 * Notification on a bound link: kill that link's server process. Sent by
 * `lsp reload` when the generic reload path decides the server is wedged, or
 * when the link's configuration was superseded — a plain per-session
 * `shutdown`/`exit` is intercepted by the mux so the process can linger for
 * reuse.
 */
export const MUX_RESTART_METHOD = "oms/muxRestartServer";

/** Handshake parameters identifying a reusable server process. */
export interface MuxConnectParams {
	/** Executable to spawn (the client's `resolvedCommand ?? command`). */
	command: string;
	/** Arguments passed verbatim to the executable. */
	args: string[];
	/** Workspace root the server runs in; part of the server identity key. */
	cwd: string;
	/** Extra environment overlaid on the mux worker's own env for the spawn. */
	env?: Record<string, string>;
	/**
	 * `initializationOptions` the client sends in its `initialize` request. A
	 * reused server answers `initialize` from its cached result, so the options
	 * it was started with are part of its identity.
	 */
	initializationOptions?: unknown;
}

/** Handshake result. */
export interface MuxConnectResult {
	/** Server identity key inside the mux; covers command, args, cwd, env, and initialization options. */
	key: string;
	/** True when this handshake spawned the server process. */
	spawned: boolean;
	/** Pid of the server process assigned to this link. */
	pid?: number;
}

/**
 * Server identity key used by the mux registry.
 *
 * Every input that changes what the spawned process actually *is* belongs in
 * this key: the registry spawns `[command, ...args]` in `cwd` with
 * `{ ...Bun.env, ...env }`, so two links that agree on command and cwd but
 * differ in args or env are not interchangeable. Keying on command and cwd
 * alone let an idle server started with one argument set be handed to a link
 * that asked for another, silently serving the wrong configuration from a
 * process the client believed it had configured.
 *
 * Initialization options belong in the key for the same reason. A reused
 * server answers `initialize` from the cached result of the link that started
 * it, so the options a later link sends never reach the process. Absent
 * options key like `{}`, which is what the client sends when its config has
 * none.
 *
 * Object keys are sorted at every depth so insertion order never splits one
 * identity in two, and the parts are JSON-encoded so no separator can be
 * forged from a value (`["--log-level", "4"]` stays distinct from
 * `["--log-level 4"]`). The canonical identity is SHA-256 hashed because the
 * key is returned over the handshake and included in mux logs; raw
 * environment values and initialization options can contain credentials and
 * must not leak through either surface.
 */
export function muxServerKey(params: MuxConnectParams): string {
	const identity = stableStringifyJson([
		params.command,
		params.args,
		params.cwd,
		params.env ?? {},
		params.initializationOptions ?? {},
	]);
	return `sha256:${Bun.SHA256.hash(identity, "hex")}`;
}
