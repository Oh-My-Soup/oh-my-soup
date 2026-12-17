import * as path from "node:path";
import { Worker } from "node:worker_threads";
import { isFastembedModelCached } from "@oh-my-soup/pi-mnemopi/core/fastembed-model-cache";
import { getMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { slangLibraryPath } from "@oh-my-soup/pi-mnemopi/core/slang-path";
import { $env, getFastembedCacheDir, logger, toError, withTimeout, workerHostEntry } from "@oh-my-soup/pi-utils";
import { SLANG_EMBED_WORKER_ARG } from "../cli/worker-selectors";
import { trackDownload } from "../downloads/activity";
import { GpuIdleTimer } from "../gpu/idle";
import { wrapRefCountedSubprocess } from "../subprocess/model-worker-host";
import {
	createWorkerSubprocess,
	inferenceWorkerEnv,
	logWorkerMessage,
	type RefCountedWorkerHandle,
	resolveWorkerSpawnCmd,
	SMOKE_TEST_TIMEOUT_MS,
	type SpawnedSubprocess,
} from "../subprocess/worker-client";
import {
	MNEMOPI_EMBED_IDLE_MS_ENV,
	MNEMOPI_EMBED_WORKER_ARG,
	type MnemopiEmbedModelId,
	type MnemopiEmbedWorkerInbound,
	type MnemopiEmbedWorkerOutbound,
	type SlangWorkerData,
	type SlangWorkerInbound,
	type SlangWorkerOutbound,
} from "./embed-protocol";

export type MnemopiEmbedWorkerHandle = RefCountedWorkerHandle<MnemopiEmbedWorkerInbound, MnemopiEmbedWorkerOutbound>;
type WorkerFactory = (model: MnemopiEmbedModelId, cacheDir: string | undefined) => MnemopiEmbedWorkerHandle;
type WorkerReply = Exclude<MnemopiEmbedWorkerOutbound, { type: "log" | "error" }>;
type PendingRequest = PromiseWithResolvers<WorkerReply>;

interface EmbeddingModel {
	embed(texts: string[], batchSize?: number): AsyncIterable<number[][]>;
}

interface KeyedWorker {
	key: string;
	model: string;
	cacheDir: string | undefined;
	backend: "slang" | "dx12" | "cpu" | "auto";
	library: string | undefined;
	pending: Map<string, PendingRequest>;
	handle?: MnemopiEmbedWorkerHandle;
	unsubscribe?: () => void;
	initialized?: Promise<EmbeddingModel | null>;
	loaded?: boolean;
	idleTimer: GpuIdleTimer;
}

/** Only exhausted GPU runners may replay a pending batch on CPU. */
class RetryOnCpu extends Error {}

const EMBED_REQUEST_TIMEOUT_MS = 120_000;
/**
 * A first load can include the model download, so this is generous; past it the worker is wedged
 * (issue #12276). The caller falls back to keyword-only memory and the next load spawns a fresh worker.
 */
const EMBED_INIT_TIMEOUT_MS = 15 * 60_000;
const SLANG_STARTUP_TIMEOUT_MS = 120_000;
const SLANG_SHUTDOWN_TIMEOUT_MS = 5_000;

/** The child inherits model download and proxy settings. */
export function createMnemopiEmbedSubprocess(): SpawnedSubprocess<MnemopiEmbedWorkerOutbound> {
	return createWorkerSubprocess<MnemopiEmbedWorkerOutbound>({
		spawnCommand: resolveWorkerSpawnCmd(MNEMOPI_EMBED_WORKER_ARG),
		env: inferenceWorkerEnv(),
		exitLabel: "mnemopi embed subprocess",
		reportCleanExit: true,
	});
}

function createCpuWorker(): MnemopiEmbedWorkerHandle {
	return wrapRefCountedSubprocess(createMnemopiEmbedSubprocess(), "mnemopi-embed");
}

/** Start a dedicated thread. The GPU library loads only on the first model request. */
export function createSlangEmbedWorker(): MnemopiEmbedWorkerHandle {
	return spawnSlangEmbedWorker(slangLibraryPath());
}

function spawnSlangEmbedWorker(library: string | undefined): MnemopiEmbedWorkerHandle {
	const entry = workerHostEntry();
	const thread = new Worker(entry ?? new URL("./slang-worker.ts", import.meta.url), {
		argv: entry ? [SLANG_EMBED_WORKER_ARG] : [],
		workerData: { library } satisfies SlangWorkerData,
	});
	const closed = Promise.withResolvers<void>();
	const errors = new Set<(error: Error) => void>();
	const messages = new Set<(message: MnemopiEmbedWorkerOutbound) => void>();
	let startup: Timer | undefined;
	let exited = false;
	let closing = false;
	let stopped = false;
	const fail = (error: Error) => {
		clearTimeout(startup);
		for (const handler of errors) handler(error);
	};
	thread.on("error", error => fail(toError(error)));
	thread.on("messageerror", () => fail(new Error("Slang worker message could not be decoded")));
	thread.once("exit", code => {
		exited = true;
		closed.resolve();
		if (!stopped) fail(new Error(`Slang worker exited with code ${code}`));
	});
	thread.on("message", (message: SlangWorkerOutbound) => {
		if (message.type === "stopped") {
			stopped = true;
			return;
		}
		if (closing) return;
		if (message.type === "initializing") {
			// Download time is not part of the native startup budget.
			startup = setTimeout(() => fail(new Error("Slang worker startup timed out")), SLANG_STARTUP_TIMEOUT_MS);
			startup.unref();
			return;
		}
		if (message.type !== "log" && message.type !== "pong") clearTimeout(startup);
		for (const handler of messages) handler(message);
	});
	thread.unref();
	const forceStop = () => {
		thread.unref();
		void thread.terminate().catch(error => logger.debug("mnemopi-embed: Slang termination failed", { error }));
	};
	return {
		send: message => thread.postMessage(message),
		onMessage(handler) {
			messages.add(handler);
			return () => messages.delete(handler);
		},
		onError(handler) {
			errors.add(handler);
			return () => errors.delete(handler);
		},
		ref: () => thread.ref(),
		unref: () => thread.unref(),
		async terminate() {
			clearTimeout(startup);
			if (exited) return;
			closing = true;
			// Let the thread release its GPU resources before exiting. Never join
			// indefinitely on a native call that has stopped servicing messages.
			const timer = setTimeout(() => {
				forceStop();
				closed.resolve();
			}, SLANG_SHUTDOWN_TIMEOUT_MS);
			try {
				thread.postMessage({ type: "shutdown", id: "shutdown" } satisfies SlangWorkerInbound);
				await closed.promise;
			} catch (error) {
				forceStop();
				throw error;
			} finally {
				clearTimeout(timer);
			}
		},
	};
}

/** One live worker and one model initialization per backend policy, model and resolved cache directory. */
export class MnemopiEmbedClient {
	#workers = new Map<string, KeyedWorker>();
	#nextRequestId = 0;
	#factory?: WorkerFactory;
	#requestTimeoutMs: number;
	#idleMs?: number;
	#initTimeoutMs: number;

	constructor(
		factory?: WorkerFactory,
		requestTimeoutMs = EMBED_REQUEST_TIMEOUT_MS,
		idleMs: number | undefined = Number($env[MNEMOPI_EMBED_IDLE_MS_ENV]) || undefined,
		initTimeoutMs = EMBED_INIT_TIMEOUT_MS,
	) {
		this.#factory = factory;
		this.#requestTimeoutMs = requestTimeoutMs;
		this.#idleMs = idleMs;
		this.#initTimeoutMs = initTimeoutMs;
	}

	#worker(model: string, cacheDir: string | undefined, loadedOnly = false): KeyedWorker {
		const backend = process.env.MNEMOPI_EMBEDDING_BACKEND || "auto";
		if (backend !== "slang" && backend !== "dx12" && backend !== "auto" && backend !== "cpu") {
			throw new Error(`Unknown MNEMOPI_EMBEDDING_BACKEND: ${backend}`);
		}
		const directory = path.resolve(cacheDir ?? getFastembedCacheDir());
		const key = `${backend}\u0000${model}\u0000${directory}`;
		const existing = this.#workers.get(key);
		if (loadedOnly && !existing?.loaded) throw new Error("mnemopi embedding worker is not loaded");
		if (existing) return existing;
		// Compiled workers may not see the SDK on the parent process's search path.
		const library = this.#factory || backend === "cpu" ? undefined : slangLibraryPath();
		const worker: KeyedWorker = {
			key,
			model,
			cacheDir: this.#factory ? cacheDir : directory,
			backend: backend === "auto" && !library ? "cpu" : backend,
			library,
			pending: new Map(),
			idleTimer: new GpuIdleTimer(),
		};
		this.#workers.set(key, worker);
		return worker;
	}

	/** Share both the initial cache probe and the actual model load across concurrent sessions. */
	initialize(model: MnemopiEmbedModelId, cacheDir: string | undefined): Promise<EmbeddingModel | null> {
		const worker = this.#worker(model, cacheDir);
		return (worker.initialized ??= this.#initialize(worker));
	}

	async #initialize(worker: KeyedWorker): Promise<EmbeddingModel | null> {
		const { model, cacheDir } = worker;
		const cached = await isFastembedModelCached(model, cacheDir ?? getFastembedCacheDir());
		const tracker = cached ? undefined : trackDownload(model.replace(/^fast-/, ""), { detail: "downloading" });
		try {
			const loading = (async () => {
				try {
					await this.#init(worker);
				} catch (error) {
					if (worker.backend !== "auto" || this.#workers.get(worker.key) !== worker) throw error;
					logger.warn("mnemopi-embed: Slang init failed; using CPU", { model, error: toError(error).message });
					await this.#disconnect(worker, toError(error));
					worker.backend = "cpu";
					await this.#init(worker);
				}
			})();
			// A worker that never reports ready must not pin the first turn's recall or the shutdown
			// consolidation. The catch below drops the wedged worker, so a retry spawns a fresh one.
			await withTimeout(
				loading,
				this.#initTimeoutMs,
				`mnemopi embed worker did not finish init within ${this.#initTimeoutMs}ms`,
			);
			tracker?.done();
			return { embed: (texts, batchSize) => this.#streamEmbed(model, cacheDir, texts, batchSize) };
		} catch (cause) {
			const error = toError(cause);
			tracker?.fail(error.message);
			void this.#drop(worker, error);
			if (worker.backend === "slang" || worker.backend === "dx12") {
				logger.warn("mnemopi-embed: Slang init failed", { model, error: error.message });
				throw new Error(`Slang initialization failed for ${model}: ${error.message}`, { cause });
			}
			logger.debug("mnemopi-embed: init failed", { model, error: error.message });
			return null;
		}
	}

	async #init(worker: KeyedWorker): Promise<void> {
		const { model, cacheDir } = worker;
		const reply = await this.#request(worker, { type: "init", id: String(++this.#nextRequestId), model, cacheDir });
		if (reply.type !== "ready") throw new Error(`Expected embedding readiness, got ${reply.type}`);
	}

	async *#streamEmbed(
		model: string,
		cacheDir: string | undefined,
		texts: string[],
		batchSize: number | undefined,
	): AsyncIterable<number[][]> {
		// A cached wrapper survives idle eviction. Auto must reselect a backend on first use.
		// A replacement worker can download a missing or damaged checkpoint. A
		// warm-only caller must use this live handle or abstain, even on GPU failure.
		const loadedOnly = getMnemopiRuntimeOptions()?.embeddings?.allowLocalLoad?.() === false;
		const worker = this.#worker(model, cacheDir, loadedOnly);
		const timer = this.#deadline(worker);
		let vectors: number[][];
		try {
			if (!loadedOnly && worker.backend === "auto" && !(await this.initialize(model, cacheDir))) {
				throw new Error(`Failed to initialize embedding model ${model}`);
			}
			const message = {
				type: "embed",
				id: String(++this.#nextRequestId),
				model,
				cacheDir,
				texts,
				batchSize,
			} satisfies MnemopiEmbedWorkerInbound;
			let reply: WorkerReply;
			try {
				reply = await this.#request(worker, message);
			} catch (error) {
				if (loadedOnly || !(error instanceof RetryOnCpu)) throw error;
				reply = await this.#request(worker, message);
			}
			if (reply.type !== "vectors") throw new Error(`Expected embedding vectors, got ${reply.type}`);
			vectors = reply.vectors;
		} finally {
			clearTimeout(timer);
		}
		yield vectors;
	}

	/** Probe the actual keyed transport without loading model weights or native libraries. */
	async ping(model: string, cacheDir?: string): Promise<void> {
		const worker = this.#worker(model, cacheDir);
		const timer = this.#deadline(worker);
		try {
			const reply = await this.#request(worker, { type: "ping", id: String(++this.#nextRequestId) });
			if (reply.type !== "pong") throw new Error(`Expected embedding pong, got ${reply.type}`);
		} finally {
			clearTimeout(timer);
		}
	}

	// A wedged request faults every pending call on the same worker, but never
	// tears down a replacement or another model (#7352).
	#deadline(worker: KeyedWorker): Timer {
		const timer = setTimeout(() => {
			void this.#drop(worker, new Error("mnemopi embed worker request timed out"));
		}, this.#requestTimeoutMs);
		timer.unref();
		return timer;
	}

	#connect(worker: KeyedWorker): MnemopiEmbedWorkerHandle {
		const handle = this.#factory
			? this.#factory(worker.model, worker.cacheDir)
			: worker.backend === "cpu"
				? createCpuWorker()
				: spawnSlangEmbedWorker(worker.library);
		const unsubscribeMessage = handle.onMessage(message => {
			if (message.type === "log") return logWorkerMessage(message);
			if (message.type === "error" && message.gpuUnavailable && worker.backend === "auto") {
				// Every outstanding batch on this thread shares the failed device.
				// Switch once, then let each caller replay its own batch on the same CPU child.
				logger.warn("mnemopi-embed: GPU runners unavailable; using CPU", {
					model: worker.model,
					error: message.error,
				});
				worker.backend = "cpu";
				void this.#disconnect(worker, new RetryOnCpu(message.error));
				return;
			}
			if (message.type === "ready" || message.type === "vectors") worker.loaded = true;
			const pending = worker.pending.get(message.id);
			if (message.type === "error") pending?.reject(new Error(message.error));
			else pending?.resolve(message);
		});
		const unsubscribeError = handle.onError(error => {
			logger.warn("mnemopi-embed: worker error", { error: error.message, failedRequests: worker.pending.size });
			if (worker.backend === "auto" && worker.pending.size > 0) void this.#disconnect(worker, error);
			else void this.#drop(worker, error);
		});
		worker.unsubscribe = () => {
			unsubscribeMessage();
			unsubscribeError();
		};
		return handle;
	}

	async #request(worker: KeyedWorker, message: MnemopiEmbedWorkerInbound): Promise<WorkerReply> {
		if (this.#workers.get(worker.key) !== worker) throw new Error("mnemopi embed worker terminated");
		const handle = (worker.handle ??= this.#connect(worker));
		const pending = Promise.withResolvers<WorkerReply>();
		// Headless recall must hold the event loop until the last request settles (#12067).
		if (!worker.pending.size) {
			worker.idleTimer.clear();
			handle.ref();
		}
		worker.pending.set(message.id, pending);
		try {
			handle.send(message);
			return await pending.promise;
		} finally {
			if (worker.pending.delete(message.id) && !worker.pending.size) {
				handle.unref();
				worker.idleTimer.arm(() => void this.#drop(worker, new Error("mnemopi embed worker idle")), this.#idleMs);
			}
		}
	}

	async #disconnect(worker: KeyedWorker, error: Error): Promise<void> {
		worker.idleTimer.clear();
		const handle = worker.handle;
		worker.handle = undefined;
		worker.loaded = false;
		worker.unsubscribe?.();
		worker.unsubscribe = undefined;
		for (const request of worker.pending.values()) request.reject(error);
		worker.pending.clear();
		await handle?.terminate().catch(reason => logger.debug("mnemopi-embed: shutdown failed", { reason }));
	}

	async #drop(worker: KeyedWorker, error: Error): Promise<void> {
		if (this.#workers.get(worker.key) !== worker) return;
		this.#workers.delete(worker.key);
		await this.#disconnect(worker, error);
	}

	async terminate(): Promise<void> {
		const error = new Error("mnemopi embed worker terminated");
		await Promise.all(Array.from(this.#workers.values(), worker => this.#drop(worker, error)));
	}
}

export const mnemopiEmbedClient = new MnemopiEmbedClient();

export async function shutdownMnemopiEmbedClient(): Promise<void> {
	await mnemopiEmbedClient.terminate();
}

/** Exercise both transports without requiring a GPU or model downloads. */
export async function smokeTestMnemopiEmbedWorker({
	timeoutMs = SMOKE_TEST_TIMEOUT_MS,
}: {
	timeoutMs?: number;
} = {}): Promise<void> {
	for (const factory of [createCpuWorker, createSlangEmbedWorker]) {
		const client = new MnemopiEmbedClient(factory, timeoutMs);
		try {
			await client.ping("smoke");
		} finally {
			await client.terminate();
		}
	}
}
