import * as fs from "node:fs/promises";
import * as path from "node:path";
import { scheduler } from "node:timers/promises";
import { parentPort, Worker, workerData } from "node:worker_threads";
import {
	type FileLockHandle,
	getGlobalDaemonRuntimeRoot,
	logger,
	postmortem,
	tryAcquireFileLock,
	untilAborted,
	withTimeout,
} from "@oh-my-soup/pi-utils";
import { consumeWorkerInbox, isWorkerHostSelector, workerHostEntry } from "@oh-my-soup/pi-utils/worker-host";

const STOP_TIMEOUT_MS = 5_000;
const PROBE_INTERVAL_MS = 100;

type ServiceEvent = "ready" | "stopping" | "stopped" | { error: string };
interface LocalService {
	ready: Promise<void>;
	stopping?: Promise<void>;
	stop(): Promise<void>;
}

const owned = new Map<string, LocalService>();
const starting = new Map<string, { controller: AbortController; promise: Promise<void> }>();

/** The lease stays with the worker through its final writes, even after the listener closes. */
function launch(
	selector: string,
	fallback: URL,
	endpoint: string,
	data: Record<string, string>,
	lease: FileLockHandle,
): LocalService {
	const host = workerHostEntry();
	const worker = new Worker(host ?? fallback, { argv: host ? [selector] : [], workerData: data });
	const ready = Promise.withResolvers<void>();
	const exited = Promise.withResolvers<void>();
	let terminating = false;
	const terminate = (): void => {
		if (terminating) return;
		terminating = true;
		void worker.terminate().catch(error => logger.warn("Service thread termination failed", { selector, error }));
	};
	const watchShutdown = (): Promise<void> => {
		service.stopping ??= withTimeout(exited.promise, STOP_TIMEOUT_MS, `${selector} shutdown timed out`).catch(
			error => {
				logger.warn("Forcing service thread shutdown", { selector, error });
				terminate();
			},
		);
		return service.stopping;
	};
	const service: LocalService = {
		ready: ready.promise,
		stop() {
			if (service.stopping) return service.stopping;
			try {
				worker.postMessage("stop");
			} catch {
				terminate();
			}
			return watchShutdown();
		},
	};
	const fail = (error: Error): void => {
		ready.reject(error);
		logger.warn("Service thread failed", { selector, error });
		terminate();
	};
	worker.on("error", fail);
	worker.on("message", (message: ServiceEvent) => {
		if (message === "ready") ready.resolve();
		else if (message === "stopping") void watchShutdown();
		// The callback has released the listener and finished cleanup. Don't rely
		// on the worker event loop draining (the inbox itself can keep it alive).
		else if (message === "stopped") terminate();
		else fail(new Error(`${selector}: ${message.error}`));
	});
	worker.once("exit", code => {
		terminating = true;
		ready.reject(new Error(`${selector} exited before readiness (code ${code})`));
		exited.resolve();
		unregister();
		owned.delete(endpoint);
		lease.release();
	});
	owned.set(endpoint, service);
	const unregister = postmortem.register(selector, service.stop);
	worker.unref();
	return service;
}

/** Adopt a responsive peer, or hold an endpoint lease and serve it from this process. */
export async function ensureServiceThread(
	selector: string,
	fallback: URL,
	endpoint: string,
	data: Record<string, string>,
	probe: () => Promise<boolean>,
	timeoutMs: number,
): Promise<void> {
	const pending = starting.get(endpoint);
	if (pending) return pending.promise;
	const controller = new AbortController();
	const { signal } = controller;
	const timer = setTimeout(() => {
		controller.abort(new Error(`${selector} startup timed out after ${timeoutMs}ms`));
	}, timeoutMs);
	const unregister = postmortem.register(`${selector}:startup`, () => controller.abort());
	const ping = () => untilAborted(signal, probe);
	async function ensure(): Promise<void> {
		if ((await ping()) && !owned.get(endpoint)?.stopping) return;
		// A Windows pipe name isn't a path. Use a profile-independent lease key
		// for every transport, including Unix sockets shared across profiles.
		const dir = getGlobalDaemonRuntimeRoot();
		await untilAborted(signal, fs.mkdir(dir, { recursive: true, mode: 0o700 }));
		const target = path.join(dir, `service-${Bun.hash.wyhash(endpoint).toString(16)}`);
		for (;;) {
			signal.throwIfAborted();
			const lease = tryAcquireFileLock(target);
			if (!lease) {
				// A competing starter keeps the lease for its entire lifetime.
				await scheduler.wait(PROBE_INTERVAL_MS, { signal });
				if ((await ping()) && !owned.get(endpoint)?.stopping) return;
				continue;
			}
			let local: LocalService | undefined;
			try {
				if (await ping()) return;
				signal.throwIfAborted();
				local = launch(selector, fallback, endpoint, data, lease);
				try {
					await untilAborted(signal, local.ready);
				} catch (error) {
					// An older host without this lease may have won the bind race.
					if (!signal.aborted && (await ping())) return;
					throw error;
				}
				if (!(await ping()) || local.stopping) throw new Error(`${selector} did not answer at ${endpoint}`);
				return;
			} catch (error) {
				if (local) void local.stop();
				throw error;
			} finally {
				if (!local) lease.release();
			}
		}
	}
	const promise = ensure().finally(() => {
		starting.delete(endpoint);
		unregister();
		clearTimeout(timer);
	});
	starting.set(endpoint, { controller, promise });
	return promise;
}

/** Cancel an outstanding ensure and stop only the worker owned by this isolate. */
export async function stopServiceThread(endpoint: string): Promise<void> {
	const pending = starting.get(endpoint);
	pending?.controller.abort();
	await owned.get(endpoint)?.stop();
	await pending?.promise.catch(() => {});
}

/** In a single-file bundle every module shares Bun.main. Only a selector-free worker starts itself. */
export function isDirectServiceThread(modulePath: string): boolean {
	return !Bun.isMainThread && Bun.main === modulePath && !process.argv.some(isWorkerHostSelector);
}

let requestStop: (() => void) | undefined;

/** Request the same graceful cleanup for idle expiry and protocol shutdown. */
export function endServiceThread(): void {
	requestStop?.();
}

/** Stop interrupts startup immediately and runs cleanup once the service has bound. */
export function serveInThread(
	start: (data: Record<string, string>, signal: AbortSignal) => Promise<() => Promise<void>>,
): void {
	const port = parentPort;
	if (!port) throw new Error("Service thread requires a parent port");
	const stop = Promise.withResolvers<void>();
	const controller = new AbortController();
	requestStop = () => {
		requestStop = undefined;
		port.postMessage("stopping");
		controller.abort();
		stop.resolve();
	};
	const handle = (message: unknown): void => {
		if (message === "stop") endServiceThread();
	};
	const inbox = consumeWorkerInbox();
	if (inbox) inbox.bind(handle);
	else port.on("message", handle);

	void (async () => {
		if (!controller.signal.aborted) {
			const close = await start(workerData, controller.signal);
			if (!controller.signal.aborted) port.postMessage("ready");
			await stop.promise;
			await close();
		}
		port.postMessage("stopped");
	})().catch(error => port.postMessage({ error: String(error) } satisfies ServiceEvent));
}
