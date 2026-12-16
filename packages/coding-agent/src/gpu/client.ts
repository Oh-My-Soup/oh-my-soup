import * as path from "node:path";
import {
	filterChildShellEnv,
	isFullyQualifiedPath,
	logger,
	normalizePathForComparison,
	relativePathWithinNormalizedRoot,
	withTimeout,
} from "@oh-my-soup/pi-utils";
import {
	createWorkerHandle,
	createWorkerSubprocess,
	nativeLibraryPathOverlay,
	resolveWorkerSpawnCmd,
	SMOKE_TEST_TIMEOUT_MS,
	type SpawnedSubprocess,
	type WorkerHandle,
} from "../subprocess/worker-client";
import { isThenable } from "../utils/ipc";
import { GpuIdleTimer } from "./idle";
import {
	GPU_WORKER_ARG,
	type GpuInbound,
	type GpuJob,
	type GpuOutbound,
	type GpuResult,
	type GpuStatus,
	MAX_VALUES,
} from "./protocol";

// At most eight pairs of input buffers, including the one being processed.
const MAX_PENDING = 8;
const REQUEST_TIMEOUT_MS = 60_000;

interface Request {
	message: GpuInbound;
	reply: PromiseWithResolvers<GpuOutbound>;
}

interface GpuWorker {
	spawned: SpawnedSubprocess<GpuOutbound>;
	handle: WorkerHandle<GpuInbound, GpuOutbound>;
}

function workerEnvironment(): Record<string, string> {
	// A project dotenv must not select native code for an automatic warmup.
	const cwd = process.cwd();
	const env = filterChildShellEnv(Bun.env, cwd);
	Object.assign(env, nativeLibraryPathOverlay(env, process.platform));
	const root = normalizePathForComparison(cwd);
	const outsideProject = (entry: string): boolean =>
		isFullyQualifiedPath(entry) && relativePathWithinNormalizedRoot(root, normalizePathForComparison(entry)) === null;
	for (const key in env) {
		switch (key.toUpperCase()) {
			case "SLANG_DIR":
				if (!outsideProject(env[key])) delete env[key];
				break;
			case "PATH":
			case "LD_LIBRARY_PATH":
			case "DYLD_LIBRARY_PATH":
			case "VK_DRIVER_FILES":
			case "VK_ICD_FILENAMES":
			case "VK_ADD_DRIVER_FILES":
			case "VK_LAYER_PATH":
			case "VK_ADD_LAYER_PATH": {
				const paths = env[key].split(path.delimiter).filter(outsideProject);
				if (paths.length) env[key] = paths.join(path.delimiter);
				else delete env[key];
				break;
			}
		}
	}
	return env;
}

/** One synchronous computation per process at a time, so cancellation can interrupt even a blocked driver. */
export class GpuClient {
	readonly #idleMs?: number;
	readonly #pending = new Map<string, Request>();
	#nextId = 0;
	#worker?: GpuWorker;
	#active?: Request;
	readonly #idle = new GpuIdleTimer();
	#stopping?: Promise<void>;
	#status: GpuStatus = { backend: "cold" };

	constructor(idleMs?: number) {
		this.#idleMs = idleMs;
	}

	status(): GpuStatus {
		return { ...this.#status };
	}

	async warm(): Promise<GpuStatus> {
		const reply = await this.#request({ type: "warm", id: String(++this.#nextId) });
		return reply.status;
	}

	async compute(job: GpuJob, signal?: AbortSignal): Promise<GpuResult> {
		signal?.throwIfAborted();
		if (job.a.length > MAX_VALUES || (job.b && job.b.length > MAX_VALUES)) {
			throw new RangeError(`GPU inputs cannot exceed ${MAX_VALUES} values each`);
		}
		const reply = await this.#request({ type: "compute", id: String(++this.#nextId), job }, signal);
		if (reply.type !== "result") throw new Error("Expected GPU computation result");
		return reply.result;
	}

	async #request(message: GpuInbound, signal?: AbortSignal): Promise<GpuOutbound> {
		if (this.#pending.size >= MAX_PENDING) throw new Error("GPU request queue is full");
		const request = { message, reply: Promise.withResolvers<GpuOutbound>() };
		this.#pending.set(message.id, request);
		// Include queue time in the bound. A cancelled waiter never touches the running request.
		const abort = () => this.#cancel(request, signal?.reason);
		signal?.addEventListener("abort", abort, { once: true });
		const timer = setTimeout(() => this.#cancel(request, new Error("GPU request timed out")), REQUEST_TIMEOUT_MS);
		try {
			this.#dispatch();
			const response = await request.reply.promise;
			if (response.type === "error") throw new Error(response.error);
			return response;
		} finally {
			clearTimeout(timer);
			signal?.removeEventListener("abort", abort);
		}
	}

	#cancel(request: Request, reason: unknown): void {
		if (!this.#pending.delete(request.message.id)) return;
		request.reply.reject(reason);
		if (this.#active === request) {
			this.#active = undefined;
			void this.#stopWorker();
		}
	}

	#dispatch(): void {
		if (this.#active || this.#stopping) return;
		this.#idle.clear();
		const request = this.#pending.values().next().value;
		if (!request) {
			if (this.#worker) {
				this.#worker.spawned.proc.unref();
				this.#idle.arm(() => {
					if (!this.#pending.size) void this.#stopWorker();
				}, this.#idleMs);
			}
			return;
		}
		this.#active = request;
		try {
			if (this.#worker) this.#worker.spawned.proc.ref();
			else this.#worker = this.#spawn();
			this.#worker.handle.send(request.message);
		} catch (error) {
			this.#cancel(request, error);
		}
	}

	#spawn(): GpuWorker {
		const spawnCommand = resolveWorkerSpawnCmd(GPU_WORKER_ARG, { sameBuild: true });
		// Do not let Bun reload the project's .env or bunfig after filtering the environment.
		spawnCommand.cwd ??= path.dirname(process.execPath);
		const spawned = createWorkerSubprocess<GpuOutbound>({
			spawnCommand,
			env: workerEnvironment(),
			exitLabel: "GPU compute worker",
			reportCleanExit: true,
			unref: false,
		});
		const handle = createWorkerHandle<GpuInbound, GpuOutbound>(spawned, message => {
			const sent: unknown = spawned.proc.send(message);
			if (isThenable(sent)) {
				sent.then(undefined, error => {
					if (this.#active?.message.id === message.id) this.#cancel(this.#active, error);
				});
			}
		});
		handle.onMessage(response => {
			const request = this.#active;
			if (!request || response.id !== request.message.id) return;
			this.#status = { ...response.status };
			this.#pending.delete(response.id);
			this.#active = undefined;
			request.reply.resolve(response);
			this.#dispatch();
		});
		handle.onError(error => {
			if (this.#worker?.handle !== handle) return;
			if (this.#active) this.#cancel(this.#active, error);
			else void this.#stopWorker();
		});
		return { spawned, handle };
	}

	#stopWorker(): Promise<void> {
		this.#idle.clear();
		if (this.#stopping) return this.#stopping;
		const worker = this.#worker;
		if (!worker) {
			this.#dispatch();
			return Promise.resolve();
		}
		this.#worker = undefined;
		this.#status = { backend: "cold" };
		// terminate() sends SIGKILL; wait for the actual exit before allocating a replacement device.
		this.#stopping = worker.handle
			.terminate()
			.then(() => withTimeout(worker.spawned.stderrDrained, 5_000, "GPU worker did not exit after SIGKILL"))
			.catch(error => logger.warn("GPU worker shutdown failed", { error }))
			.finally(() => {
				this.#stopping = undefined;
				this.#dispatch();
			});
		return this.#stopping;
	}

	terminate(): Promise<void> {
		const error = new Error("GPU worker terminated");
		for (const request of this.#pending.values()) request.reply.reject(error);
		this.#pending.clear();
		this.#active = undefined;
		return this.#stopWorker();
	}
}

export const gpuClient = new GpuClient();

export async function smokeTestGpuWorker(): Promise<void> {
	const client = new GpuClient();
	try {
		const { values } = await client.compute(
			{ op: "sum", a: new Float32Array([1, 2, 3]), device: "cpu" },
			AbortSignal.timeout(SMOKE_TEST_TIMEOUT_MS),
		);
		if (!(values instanceof Float32Array) || values.length !== 1 || values[0] !== 6) {
			throw new Error("GPU worker smoke test returned an incorrect CPU sum");
		}
	} finally {
		await client.terminate();
	}
}
