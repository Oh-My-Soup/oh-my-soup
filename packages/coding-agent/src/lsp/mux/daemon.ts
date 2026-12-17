/** Client for the project-wide LSP mux hosted by the first OMS to need it. */
import { IpcConnection, ipcEndpoint } from "@oh-my-soup/pi-natives";
import { getDaemonRuntimeDir, logger, TempDir, toError, untilAborted } from "@oh-my-soup/pi-utils";
import { LSP_MUX_WORKER_ARG } from "../../cli/worker-selectors";
import { canonicalProjectDir } from "../../daemon/paths";
import { encodeMessageFrame, MessageFramer } from "../../jsonrpc/message-framing";
import { ensureServiceThread, stopServiceThread } from "../../subprocess/service-thread";
import { SMOKE_TEST_TIMEOUT_MS } from "../../subprocess/worker-client";
import type { LspJsonRpcRequest, LspJsonRpcResponse, LspTransport, LspWriteSink } from "../types";
import {
	type LspIdentitySplit,
	MUX_CONNECT_METHOD,
	MUX_PING_METHOD,
	MUX_PING_RESULT,
	MUX_SERVER_EXIT_STDERR_BYTES,
	type MuxConnectParams,
	type MuxConnectResult,
	type MuxServerExit,
	parseMuxServerExit,
} from "./protocol";

const CONNECT_TIMEOUT_MS = 3_000;
const HANDSHAKE_TIMEOUT_MS = 10_000;
const PROBE_TIMEOUT_MS = 1_500;
const READY_TIMEOUT_MS = 15_000;
/** Final link bytes kept to find the mux's server-exit frame; well above its size. */
const EXIT_TAIL_BYTES = 4 * MUX_SERVER_EXIT_STDERR_BYTES;

interface MuxLinkReader {
	data(chunk: Uint8Array): void;
	close(): void;
}

/**
 * Raw mux connection whose single `startRaw()` feeds swappable readers: the
 * handshake reads first, then the transport takes over. Chunks and the close
 * event arriving while no reader is attached are held for the next one.
 */
class MuxLink {
	readonly connection: IpcConnection;
	readonly #held: Uint8Array[] = [];
	#reader?: MuxLinkReader;
	#closed = false;

	constructor(connection: IpcConnection) {
		this.connection = connection;
		connection.startRaw(
			chunk => {
				if (this.#reader) this.#reader.data(chunk);
				else this.#held.push(chunk);
			},
			() => {
				this.#closed = true;
				this.#reader?.close();
			},
		);
	}

	/** Route data and close to `reader`, replaying anything held first; `undefined` detaches. */
	attach(reader: MuxLinkReader | undefined): void {
		this.#reader = reader;
		if (!reader) return;
		while (this.#reader === reader) {
			const chunk = this.#held.shift();
			if (!chunk) break;
			reader.data(chunk);
		}
		if (this.#closed && this.#reader === reader) reader.close();
	}
}

/**
 * Send one request on a fresh link and await its response. Used only
 * before the transport takes over the link; leftover bytes after the
 * response are returned so the transport's stream can replay them.
 */
function requestOnLink(
	link: MuxLink,
	request: LspJsonRpcRequest,
	timeoutMs: number,
): Promise<{ response: LspJsonRpcResponse; leftover: Buffer }> {
	const { promise, resolve, reject } = Promise.withResolvers<{ response: LspJsonRpcResponse; leftover: Buffer }>();
	const framer = new MessageFramer(Buffer.alloc(0));
	const timer = setTimeout(() => {
		cleanup();
		reject(new Error(`LSP mux ${request.method} timed out`));
	}, timeoutMs);
	const data = (chunk: Uint8Array) => {
		try {
			framer.push(chunk);
			for (const text of framer.drain(() => {})) {
				let message: LspJsonRpcResponse;
				try {
					message = JSON.parse(text);
				} catch (error) {
					cleanup();
					reject(toError(error));
					return;
				}
				if (message.id !== request.id) continue;
				cleanup();
				if (message.error) reject(new Error(`LSP mux ${request.method} failed: ${message.error.message}`));
				else resolve({ response: message, leftover: framer.remainder() });
				return;
			}
		} catch (error) {
			cleanup();
			link.connection.destroy();
			reject(toError(error));
		}
	};
	const close = () => {
		cleanup();
		reject(new Error("LSP mux connection closed during handshake"));
	};
	const cleanup = () => {
		clearTimeout(timer);
		link.attach(undefined);
	};
	link.attach({ data, close });
	link.connection.send(encodeMessageFrame(request));
	return promise;
}

/**
 * Wrap a connected, handshaken mux link as an {@link LspTransport}.
 * Connection close maps to a "process exit" so the LSP client's crash-recovery
 * path treats a dead mux exactly like a dead server: with the server's real
 * exit code and stderr when the final frame reports them, else code 0 (the mux
 * went away).
 */
function linkTransport(
	link: MuxLink,
	leftover: Buffer,
	pid: number | undefined,
	identitySplit: LspIdentitySplit | undefined,
): LspTransport {
	const { connection } = link;
	const exited = Promise.withResolvers<number>();
	let exitCode: number | null = null;
	let serverExit: MuxServerExit | undefined;
	let needDrain = false;
	const tail: Uint8Array[] = [];
	let tailBytes = 0;
	const keepTail = (chunk: Uint8Array) => {
		tail.push(chunk);
		tailBytes += chunk.byteLength;
		while (tail.length > 1 && tailBytes - tail[0]!.byteLength >= EXIT_TAIL_BYTES) {
			tailBytes -= tail.shift()!.byteLength;
		}
	};
	const stdout = new ReadableStream<Uint8Array>({
		start(controller) {
			if (leftover.byteLength > 0) {
				const chunk = new Uint8Array(leftover);
				controller.enqueue(chunk);
				keepTail(chunk);
			}
			link.attach({
				data: chunk => {
					controller.enqueue(chunk);
					keepTail(chunk);
				},
				close: () => {
					try {
						controller.close();
					} catch {
						// already errored/closed
					}
					serverExit = parseMuxServerExit(Buffer.concat(tail).toString("utf-8"));
					tail.length = 0;
					exitCode = serverExit?.code ?? 0;
					exited.resolve(exitCode);
				},
			});
		},
	});
	const stdin: LspWriteSink = {
		write(data) {
			needDrain = !connection.send(data);
			return typeof data === "string" ? Buffer.byteLength(data, "utf-8") : data.byteLength;
		},
		flush() {
			if (!needDrain || connection.closed) return;
			return connection.drained().then(() => {
				needDrain = false;
			});
		},
	};
	return {
		stdin,
		stdout,
		exited: exited.promise,
		get exitCode() {
			return exitCode;
		},
		pid,
		sharedMux: true,
		identitySplit,
		kill() {
			connection.destroy();
		},
		peekStderr() {
			return serverExit?.stderr ?? "";
		},
	};
}

let nextHandshakeId = 1;

/** Dial and handshake one server link; throws on any failure. */
async function dialMuxServer(endpoint: string, params: MuxConnectParams): Promise<LspTransport> {
	const link = new MuxLink(await IpcConnection.connect(endpoint, { framing: "raw", timeoutMs: CONNECT_TIMEOUT_MS }));
	try {
		const { response, leftover } = await requestOnLink(
			link,
			{ jsonrpc: "2.0", id: `connect:${nextHandshakeId++}`, method: MUX_CONNECT_METHOD, params },
			HANDSHAKE_TIMEOUT_MS,
		);
		const result = response.result as MuxConnectResult;
		return linkTransport(link, leftover, result.pid, result.identitySplit);
	} catch (error) {
		link.connection.destroy();
		throw error;
	}
}

/** True when a mux answers the ping handshake at `endpoint`. */
async function probeMux(endpoint: string): Promise<boolean> {
	try {
		const link = new MuxLink(await IpcConnection.connect(endpoint, { framing: "raw", timeoutMs: PROBE_TIMEOUT_MS }));
		try {
			const { response } = await requestOnLink(
				link,
				{ jsonrpc: "2.0", id: "probe", method: MUX_PING_METHOD, params: null },
				PROBE_TIMEOUT_MS,
			);
			return response.result === MUX_PING_RESULT;
		} finally {
			link.connection.destroy();
		}
	} catch {
		return false;
	}
}

function ensureMux(endpoint: string, timeoutMs: number): Promise<void> {
	return ensureServiceThread(
		LSP_MUX_WORKER_ARG,
		new URL("./server.ts", import.meta.url),
		endpoint,
		{ endpoint },
		() => probeMux(endpoint),
		timeoutMs,
	);
}

/**
 * Attach to the project's mux, starting a worker only if no peer is serving it.
 * Return null on failure so the caller can spawn a private language server.
 */
export async function connectSharedLspTransport(opts: {
	command: string;
	args: string[];
	cwd: string;
	env?: Record<string, string>;
	initializationOptions: unknown;
	signal?: AbortSignal;
}): Promise<LspTransport | null> {
	try {
		opts.signal?.throwIfAborted();
		const endpoint = ipcEndpoint(getDaemonRuntimeDir(await canonicalProjectDir(opts.cwd)), "lsp-mux");
		await untilAborted(opts.signal, () => ensureMux(endpoint, READY_TIMEOUT_MS));
		return await dialMuxServer(endpoint, {
			command: opts.command,
			args: opts.args,
			cwd: opts.cwd,
			env: opts.env,
			initializationOptions: opts.initializationOptions,
		});
	} catch (error) {
		if (opts.signal?.aborted) throw error;
		logger.debug("Shared LSP transport unavailable; falling back to local spawn", {
			command: opts.command,
			cwd: opts.cwd,
			error: error instanceof Error ? error.message : String(error),
		});
		return null;
	}
}

/** Exercise worker-host mux startup and the ping handshake for distribution smoke tests. */
export async function smokeTestLspMux(): Promise<void> {
	await using temp = await TempDir.create("@oms-lsp-mux-smoke-");
	const endpoint = ipcEndpoint(temp.path(), "lsp-mux");
	try {
		await ensureMux(endpoint, SMOKE_TEST_TIMEOUT_MS);
	} finally {
		await stopServiceThread(endpoint);
	}
}
