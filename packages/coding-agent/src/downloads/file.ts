import * as fs from "node:fs";
import { fetchWithRetry, ptree } from "@oh-my-soup/pi-utils";

const TOOL_DOWNLOAD_TIMEOUT_MS = 120_000;

// Fetch and subprocess readers differ in whether their final result may carry a value.
type BodyReadResult = { done: false; value: Uint8Array } | { done: true; value?: Uint8Array };
type BodyReader = {
	read(): Promise<BodyReadResult>;
	cancel(reason?: unknown): Promise<void>;
};

function isAbortLikeError(error: unknown): boolean {
	return error instanceof Error && (error.name === "AbortError" || error.name === "TimeoutError");
}

function abortReason(signal: AbortSignal): unknown {
	return signal.reason ?? new DOMException("The operation was aborted.", "AbortError");
}

/** Read one chunk from a fetch body or subprocess pipe, rejecting as soon as `signal` aborts. */
export async function readBodyChunk(reader: BodyReader, signal: AbortSignal | undefined): Promise<BodyReadResult> {
	if (!signal) return await reader.read();
	if (signal.aborted) throw abortReason(signal);

	const abort = Promise.withResolvers<BodyReadResult>();
	const onAbort = () => abort.reject(abortReason(signal));
	signal.addEventListener("abort", onAbort, { once: true });
	try {
		return await Promise.race([reader.read(), abort.promise]);
	} finally {
		signal.removeEventListener("abort", onAbort);
	}
}

/** Expected digest and size bound of a pinned download; checked while the body streams. */
export interface DownloadIntegrity {
	sha256: string;
	maxBytes: number;
}

async function writeResponseBody(
	dest: string,
	body: NonNullable<Response["body"]>,
	signal: AbortSignal | undefined,
	integrity: DownloadIntegrity | undefined,
	onChunk: ((bytes: number) => void) | undefined,
): Promise<void> {
	const reader = body.getReader();
	const sink = Bun.file(dest).writer();
	let completed = false;
	const hasher = integrity ? new Bun.CryptoHasher("sha256") : undefined;
	let size = 0;

	try {
		while (true) {
			const { done, value } = await readBodyChunk(reader, signal);
			if (done) break;
			if (value) {
				size += value.byteLength;
				if (integrity && size > integrity.maxBytes) {
					throw new Error(`Download exceeds ${integrity.maxBytes} bytes`);
				}
				hasher?.update(value);
				await sink.write(value);
				onChunk?.(value.byteLength);
			}
		}
		await sink.end();
		if (hasher && integrity) {
			const actualHash = hasher.digest("hex");
			if (actualHash !== integrity.sha256) {
				throw new Error(`SHA256 mismatch: expected ${integrity.sha256}, got ${actualHash}`);
			}
		}
		completed = true;
	} finally {
		if (!completed) {
			await reader.cancel().catch(() => {});
			await Promise.resolve(sink.end()).catch(() => {});
			await fs.promises.rm(dest, { force: true }).catch(() => {});
		}
	}
}

/** Options for {@link downloadFile}. */
export interface DownloadFileOptions {
	signal?: AbortSignal;
	/** Bound on the whole transfer (default 2 minutes; raise it for large model weights). */
	timeoutMs?: number;
	/** Bytes written so far and the `Content-Length` total (undefined when the server omits it). */
	onProgress?: (loaded: number, total: number | undefined) => void;
	/** Reject (and remove the file) unless the body matches this digest within this size. */
	integrity?: DownloadIntegrity;
}

/**
 * Download a tool asset without handing the streaming Response to Bun.write.
 * Transient failures (5xx, 408, 429, network errors) are retried within `timeoutMs`.
 */
export async function downloadFile(url: string, dest: string, options: DownloadFileOptions = {}): Promise<void> {
	const { signal, timeoutMs = TOOL_DOWNLOAD_TIMEOUT_MS, onProgress, integrity } = options;
	const downloadSignal = ptree.combineSignals(signal, timeoutMs);
	let response: Response;
	try {
		response = await fetchWithRetry(url, { signal: downloadSignal, maxAttempts: 4, maxDelayMs: 8_000 });
		if (!response.ok) {
			throw new Error(`Failed to download: ${response.status}`);
		} else if (!response.body) {
			throw new Error("No response body");
		}
		const length = Number(response.headers.get("content-length"));
		const total = Number.isFinite(length) && length > 0 ? length : undefined;
		let loaded = 0;
		await writeResponseBody(
			dest,
			response.body,
			downloadSignal,
			integrity,
			onProgress &&
				(bytes => {
					loaded += bytes;
					onProgress(loaded, total);
				}),
		);
	} catch (err) {
		if (isAbortLikeError(err) || downloadSignal?.aborted) {
			throw new Error(`Download timed out: ${url}`);
		}
		throw err;
	}
}
