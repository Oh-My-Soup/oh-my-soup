import { type IpcConnection, IpcServer } from "@oh-my-soup/pi-natives";
import { logger, postmortem } from "@oh-my-soup/pi-utils";

// Allow a client handoff without retaining an unowned model for the full warm-cache window.
const DISCONNECTED_GRACE_MS = 5_000;

/** Writes one JSON line back to the connection a request arrived on. */
export interface JsonLineReply<Res> {
	send(message: Res): void;
}

export interface JsonLineServerOptions<Req, Res> {
	/** Log scope. */
	name: string;
	/** `postmortem` cleanup label. */
	cleanupLabel: string;
	/** Idle window (nothing {@link JsonLineServer.busy}, no request received) before exit. */
	idleMs: number;
	/** Stdout announcement for a standalone process. */
	banner?(endpoint: string): string;
	/** Notify the thread host of readiness instead of writing a banner. */
	onListening?(): void;
	/** Thread-managed services drain work before releasing the endpoint and exit through this hook. */
	onExit?(): void;
	/** Handle one parsed request line; `reply` reaches only the requesting connection. */
	onRequest(request: Req, reply: JsonLineReply<Res>): void;
	/** Runs synchronously as stop begins, before connections and the listener close. */
	beforeStop?(): void;
	/** Final cleanup; for a thread, runs after busy work settles but before ownership transfers. */
	onStop?(): Promise<void>;
}

/**
 * Newline-JSON request loop over a native {@link IpcServer}: the server half of
 * the machine-shared workers (`shared-worker.ts` is the client half;
 * `mlx-server.py` mirrors it in Python) and of the text-prediction daemon.
 * Owns one endpoint — binding, owner-only permissions, and taking over a
 * crashed predecessor's socket are native; a live owner makes {@link serve}
 * reject with `EADDRINUSE` — feeds every connection's request lines to
 * `onRequest`, and exits once idle.
 */
export class JsonLineServer<Req, Res> {
	#options: JsonLineServerOptions<Req, Res>;
	#connections = new Set<IpcConnection>();
	#inFlight = 0;
	#idleTimer: NodeJS.Timeout | undefined;
	#drained: (() => void) | undefined;
	#listener: Promise<IpcServer> | undefined;
	#endpoint = "";
	#stopped = Promise.withResolvers<void>();
	#stopping = false;

	constructor(options: JsonLineServerOptions<Req, Res>) {
		this.#options = options;
	}

	/** Bind `endpoint` and serve until shutdown; settles after cleanup and endpoint release. */
	async serve(endpoint: string): Promise<void> {
		if (this.#stopping) return this.#stopped.promise;
		this.#endpoint = endpoint;
		this.#listener = IpcServer.listen(endpoint, { framing: "lines" }, connection => this.#accept(connection));
		await this.#listener;
		const cancelCleanup = postmortem.register(this.#options.cleanupLabel, () => this.shutdown());
		try {
			if (!this.#stopping) {
				this.#armIdle();
				if (this.#options.onListening) this.#options.onListening();
				else if (this.#options.banner) process.stdout.write(`${this.#options.banner(endpoint)}\n`);
			}
			await this.#stopped.promise;
		} finally {
			cancelCleanup();
			// A readiness callback can throw after the native bind succeeded.
			if (!this.#stopping) await this.shutdown();
		}
	}

	/** Count `work` as in flight, holding off idle exit until it settles. */
	async busy<T>(work: () => Promise<T>): Promise<T> {
		this.#inFlight += 1;
		// The last completion restarts the idle window, even if its client has gone.
		if (this.#inFlight === 1) clearTimeout(this.#idleTimer);
		try {
			return await work();
		} finally {
			this.#inFlight -= 1;
			if (this.#inFlight === 0) {
				this.#drained?.();
				this.#armIdle();
			}
		}
	}

	/** Release the endpoint, then exit through the thread host or terminate the standalone process. */
	exit(reason: string): void {
		if (this.#stopping) return;
		logger.debug(`${this.#options.name}: ${reason}; exiting`, { endpoint: this.#endpoint });
		const exit = (): void => {
			if (this.#options.onExit) this.#options.onExit();
			else process.exit(0);
		};
		// Cleanup failures propagate through serve(); don't leave a second rejected promise unobserved.
		void this.shutdown().then(exit, exit);
	}

	/** Stop once without asking the host to exit. Also joins a bind still in progress. */
	shutdown(): Promise<void> {
		if (!this.#stopping) {
			this.#stopping = true;
			this.#stopped.resolve(this.#stop());
		}
		return this.#stopped.promise;
	}

	#accept(connection: IpcConnection): void {
		// While persistence owns the endpoint, reject new peers and ignore buffered requests.
		if (this.#stopping) {
			connection.destroy();
			return;
		}
		this.#connections.add(connection);
		if (this.#connections.size === 1) this.#armIdle();
		const reply: JsonLineReply<Res> = {
			send(message) {
				if (!connection.closed) connection.send(JSON.stringify(message));
			},
		};
		connection.start(
			line => {
				if (this.#stopping) return;
				let request: Req;
				try {
					request = JSON.parse(line) as Req;
				} catch (error) {
					logger.warn(`${this.#options.name}: malformed request line`, { error: String(error) });
					return;
				}
				this.#options.onRequest(request, reply);
			},
			() => {
				if (this.#connections.delete(connection) && this.#connections.size === 0) this.#armIdle();
			},
		);
	}

	#armIdle(): void {
		if (this.#stopping || this.#inFlight > 0) return;
		clearTimeout(this.#idleTimer);
		const idleMs = this.#connections.size
			? this.#options.idleMs
			: Math.min(this.#options.idleMs, DISCONNECTED_GRACE_MS);
		this.#idleTimer = setTimeout(() => this.exit(`idle for ${idleMs}ms`), idleMs);
	}

	async #close(): Promise<void> {
		for (const connection of this.#connections) connection.destroy();
		this.#connections.clear();
		const server = await this.#listener;
		this.#listener = undefined;
		await server?.close();
	}

	async #stop(): Promise<void> {
		clearTimeout(this.#idleTimer);
		try {
			this.#options.beforeStop?.();
		} finally {
			if (this.#options.onExit) {
				// Keep the endpoint bound through the final snapshot so a successor can't load stale state.
				try {
					while (this.#inFlight > 0) {
						const { promise, resolve } = Promise.withResolvers<void>();
						this.#drained = resolve;
						await promise;
						this.#drained = undefined;
					}
					await this.#options.onStop?.();
				} finally {
					await this.#close();
				}
			} else {
				// A standalone model may be wedged; never wait for it before hard exit.
				await this.#close();
				await this.#options.onStop?.();
			}
		}
	}
}
