/**
 * Client half of the project-shared blob service. The first session hosts a
 * service thread; peers use the same private HTTP socket. If the shared path
 * is unavailable, callers fall back to their local backend.
 */

import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { getDaemonRuntimeDir, logger } from "@oh-my-soup/pi-utils";
import { BLOB_BROKER_WORKER_ARG } from "../cli/worker-selectors";
import { canonicalProjectDir } from "../daemon/paths";
import { ensureServiceThread, stopServiceThread } from "../subprocess/service-thread";
import { SMOKE_TEST_TIMEOUT_MS } from "../subprocess/worker-client";
import type { BlobBackend } from "./broker";
import {
	blobBrokerConfigKey,
	type BlobBrokerDoctorRequest,
	type BlobBrokerDoctorResponse,
	type BlobBrokerInstance,
	type BlobBrokerProbeRequest,
	type BlobBrokerProbeResponse,
	type BlobBrokerPurgeRequest,
	type BlobBrokerPurgeResponse,
	type BlobBrokerStatus,
	type BlobBrokerWorkerConfig,
	blobBrokerEndpoint,
	type EnsureBlobResponse,
	type EnsureLazyCallbackRequest,
} from "./protocol";
import type { BlobPublication } from "./publication";
import type { LazyBlobFetcher } from "./store";

const PROBE_TIMEOUT_MS = 1_500;
const REQUEST_TIMEOUT_MS = 90_000;
const READY_TIMEOUT_MS = 45_000;
/** Bound contention between sessions starting with different settings. */
const ENSURE_ATTEMPTS = 3;

/** Session-side callback registry the daemon renders lazy blobs through. */
export interface RenderCallbackHost {
	/** Start (once) and describe the loopback callback server. */
	ensure(): Promise<{ port: number; token: string } | null>;
	/** Register the fetcher answering callbacks for `key`. */
	register(key: string, fetcher: LazyBlobFetcher): void;
}

async function fetchUnix<T>(socket: string, input: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
	const response = await fetch(`http://blob-broker.local${input}`, {
		...init,
		unix: socket,
		signal: AbortSignal.timeout(init?.timeoutMs ?? REQUEST_TIMEOUT_MS),
	});
	if (!response.ok) throw new Error(`blob daemon ${input} responded ${response.status}`);
	return (await response.json()) as T;
}

async function probeDaemon(socket: string): Promise<BlobBrokerInstance | null> {
	try {
		return await fetchUnix<BlobBrokerInstance>(socket, "/info", { timeoutMs: PROBE_TIMEOUT_MS });
	} catch {
		return null;
	}
}

async function projectSocket(projectDir: string): Promise<string> {
	return blobBrokerEndpoint(getDaemonRuntimeDir(await canonicalProjectDir(projectDir)));
}

async function liveBlobBrokerSocket(projectDir: string): Promise<string | null> {
	if (process.platform === "win32") return null;
	try {
		const socket = await projectSocket(projectDir);
		return (await probeDaemon(socket)) ? socket : null;
	} catch {
		return null;
	}
}

/** Query a running blob daemon without starting one; `null` means stopped. */
export async function queryBlobBrokerStatus(projectDir: string): Promise<BlobBrokerStatus | null> {
	const socket = await liveBlobBrokerSocket(projectDir);
	return socket ? fetchUnix<BlobBrokerStatus>(socket, "/status") : null;
}

/** Run diagnostics on a running blob daemon; `null` means stopped. */
export async function queryBlobBrokerDoctor(
	projectDir: string,
	request: BlobBrokerDoctorRequest = {},
): Promise<BlobBrokerDoctorResponse | null> {
	const socket = await liveBlobBrokerSocket(projectDir);
	if (!socket) return null;
	return fetchUnix<BlobBrokerDoctorResponse>(socket, "/doctor", {
		method: "POST",
		body: JSON.stringify(request),
	});
}

/**
 * Ensure the configured daemon is active, then issue an actual public health
 * request through its exposure. `null` means the daemon could not be started.
 */
export async function queryBlobBrokerProbe(
	projectDir: string,
	config: BlobBrokerWorkerConfig,
	request: BlobBrokerProbeRequest = {},
): Promise<BlobBrokerProbeResponse | null> {
	if (process.platform === "win32") return null;
	const socket = await projectSocket(projectDir);
	const info = await ensureBlobDaemon(socket, config).catch(error => {
		logger.debug("Blob service probe could not start", { error });
		return null;
	});
	if (!info) return null;
	return fetchUnix<BlobBrokerProbeResponse>(socket, "/probe", {
		method: "POST",
		headers: { "if-match": info.instanceId },
		body: JSON.stringify(request),
	});
}

/** Preview or apply cleanup on a running daemon; `null` means stopped. */
export async function queryBlobBrokerPurge(
	projectDir: string,
	request: BlobBrokerPurgeRequest = {},
): Promise<BlobBrokerPurgeResponse | null> {
	const socket = await liveBlobBrokerSocket(projectDir);
	if (!socket) return null;
	return fetchUnix<BlobBrokerPurgeResponse>(socket, "/purge", {
		method: "POST",
		body: JSON.stringify(request),
	});
}

async function ensureBlobDaemon(
	socket: string,
	config: BlobBrokerWorkerConfig,
	timeoutMs = READY_TIMEOUT_MS,
): Promise<BlobBrokerInstance | null> {
	await fs.mkdir(path.dirname(socket), { recursive: true, mode: 0o700 });
	const configJson = JSON.stringify(config);
	const wantKey = blobBrokerConfigKey(config);
	let stopping: string | undefined;
	let matched: BlobBrokerInstance | undefined;
	const probe = async () => {
		const live = await probeDaemon(socket);
		if (!live) return false;
		if (live.configKey === wantKey) {
			matched = live;
			return true;
		}
		// Only the observed instance may retire. Its lifetime lock protects the
		// socket while it flushes the index and releases the public exposure.
		if (!live.instanceId) throw new Error("Cannot replace an unrecognized blob service");
		if (stopping !== live.instanceId) {
			await fetchUnix(socket, "/shutdown", {
				method: "POST",
				headers: { "if-match": live.instanceId },
				timeoutMs: PROBE_TIMEOUT_MS,
			});
			stopping = live.instanceId;
		}
		return false;
	};
	for (let attempt = 0; attempt < ENSURE_ATTEMPTS; attempt++) {
		await ensureServiceThread(
			BLOB_BROKER_WORKER_ARG,
			new URL("./server.ts", import.meta.url),
			socket,
			{ endpoint: socket, configJson },
			probe,
			timeoutMs,
		);
		// A concurrent local caller may have started a different configuration.
		const info = matched ?? (await probeDaemon(socket));
		if (info?.configKey === wantKey) return info;
	}
	return null;
}

class DaemonBlobBackend implements BlobBackend {
	#socket: string;
	#callbacks: RenderCallbackHost;
	#headers: Record<string, string>;
	readonly supportsLazy: boolean;

	constructor(socket: string, info: BlobBrokerInstance, callbacks: RenderCallbackHost) {
		this.#socket = socket;
		this.#callbacks = callbacks;
		this.#headers = { "if-match": info.instanceId };
		this.supportsLazy = info.lazy;
	}

	async ensureBlob(
		key: string,
		mimeType: string,
		getBytes: () => Uint8Array,
		getBase64?: () => string,
	): Promise<BlobPublication | null> {
		try {
			// Probe first: persisted/live registrations answer without the bytes
			// ever crossing the socket — the common case on every turn after the
			// first, and on conversation resume.
			const probe = await fetchUnix<EnsureBlobResponse>(this.#socket, "/blob", {
				method: "POST",
				headers: this.#headers,
				body: JSON.stringify({ key, mimeType }),
			});
			if (probe.publication) return probe.publication;
			const { publication } = await fetchUnix<EnsureBlobResponse>(this.#socket, "/blob", {
				method: "POST",
				headers: this.#headers,
				body: JSON.stringify({ key, mimeType, data: getBase64?.() ?? getBytes().toBase64() }),
			});
			return publication ?? null;
		} catch (error) {
			logger.debug("blob daemon ensure failed", {
				error: error instanceof Error ? error.message : String(error),
			});
			return null;
		}
	}

	async ensureLazy(key: string, mimeType: string, fetcher: LazyBlobFetcher): Promise<BlobPublication | null> {
		if (!this.supportsLazy) return null;
		const callback = await this.#callbacks.ensure();
		if (!callback) return null;
		this.#callbacks.register(key, fetcher);
		try {
			const { publication } = await fetchUnix<EnsureBlobResponse>(this.#socket, "/lazy", {
				method: "POST",
				headers: this.#headers,
				body: JSON.stringify({
					key,
					mimeType,
					callbackPort: callback.port,
					callbackToken: callback.token,
				} satisfies EnsureLazyCallbackRequest),
			});
			return publication ?? null;
		} catch (error) {
			logger.debug("blob daemon lazy ensure failed", {
				error: error instanceof Error ? error.message : String(error),
			});
			return null;
		}
	}

	stop(): void {
		// The project service can still be serving publications for other sessions.
	}
}

/**
 * Connect the project-shared blob daemon, starting it when necessary.
 * Returns `null` (after a debug log) when the shared path is unavailable —
 * including on Windows, where the control plane's Unix socket cannot bind —
 * so the caller falls back to an in-process backend.
 */
export async function connectDaemonBlobBackend(
	projectDir: string,
	config: BlobBrokerWorkerConfig,
	callbacks: RenderCallbackHost,
): Promise<BlobBackend | null> {
	if (process.platform === "win32") return null;
	try {
		const socket = await projectSocket(projectDir);
		const info = await ensureBlobDaemon(socket, config);
		if (!info) return null;
		return new DaemonBlobBackend(socket, info, callbacks);
	} catch (error) {
		logger.debug("Shared blob daemon unavailable; falling back to in-process broker", {
			error: error instanceof Error ? error.message : String(error),
		});
		return null;
	}
}

/** Exercise the real service thread, private control plane, and public origin. */
export async function smokeTestBlobBroker(): Promise<void> {
	const dir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-blob-"));
	const socket = blobBrokerEndpoint(dir);
	const config: BlobBrokerWorkerConfig = {
		kind: "direct",
		options: {},
		credentials: {},
		bindHost: "127.0.0.1",
	};
	try {
		const info = await ensureBlobDaemon(socket, config, SMOKE_TEST_TIMEOUT_MS);
		if (!info) throw new Error("blob broker smoke failed: no matching /info response");
		const { publication } = await fetchUnix<EnsureBlobResponse>(socket, "/blob", {
			method: "POST",
			body: JSON.stringify({
				key: "smoke",
				mimeType: "image/png",
				data: Buffer.from("smoke-test").toString("base64"),
			}),
		});
		if (!publication) throw new Error("blob broker smoke failed: ensure returned no publication");
		if (publication.destination !== "direct" || publication.bytes !== 10) {
			throw new Error("blob broker smoke failed: ensure returned incomplete publication metadata");
		}
		const served = await fetch(publication.url);
		if (!served.ok || (await served.text()) !== "smoke-test") {
			throw new Error(`blob broker smoke failed: blob roundtrip returned ${served.status}`);
		}
		const status = await fetchUnix<BlobBrokerStatus>(socket, "/status");
		if (status.metrics.activeBlobs !== 1 || status.metrics.hits !== 1 || status.metrics.bytesServed !== 10) {
			throw new Error("blob broker smoke failed: status metrics did not roundtrip");
		}
	} finally {
		try {
			await stopServiceThread(socket);
		} finally {
			await fs.rm(dir, { recursive: true, force: true });
		}
	}
}
