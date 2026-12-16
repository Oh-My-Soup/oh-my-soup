import * as fsp from "node:fs/promises";
import { type ApiKey, getOpenRouterHeaders, withAuth } from "@oh-my-soup/pi-ai";
import { ProviderHttpError } from "@oh-my-soup/pi-ai/error";
import { hostMatchesUrl } from "@oh-my-soup/pi-catalog/hosts";
import {
	$env,
	$flag,
	extractHttpStatusFromError,
	fetchWithRetry,
	getFastembedCacheDir,
	isEnoent,
	logger,
	withLoopPhase,
} from "@oh-my-soup/pi-utils";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import { openCpuEncoder } from "./encoder-cpu";
import { type EmbeddingModelId, ensureEmbeddingModel } from "./fastembed-model-cache";
import { OnnxDecodeError } from "./onnx-reader";
import {
	type EmbeddingOutput,
	getMnemopiRuntimeOptions,
	mnemopiDebugEnabled,
	resolveEmbeddingProvider,
} from "./runtime-options";
import { openSlangEncoder, SlangUnavailableError } from "./slang-encoder";
import { slangLibraryPath } from "./slang-path";
import { clipToWindow, DEFAULT_INPUT_CHARS } from "./text-window";

export type { EmbeddingOutput } from "./runtime-options";
export { cosineSimilarity } from "./vector-math";

export type Vector = Float32Array;
export type EmbeddingMatrix = Vector[];

export interface EmbeddingProvider {
	embed(texts: readonly string[]): EmbeddingOutput | Promise<EmbeddingOutput>;
	available?(): boolean | Promise<boolean>;
}

export type StandardEmbeddingModel = EmbeddingModelId;

export interface LocalEmbeddingModel {
	embed(texts: string[], batchSize?: number): EmbeddingOutput;
	queryEmbed?(query: string): Promise<number[]>;
	close?(): void | Promise<void>;
}

export type LocalModelInitOptions = {
	model: StandardEmbeddingModel;
	cacheDir?: string;
	showDownloadProgress?: boolean;
};
export type LocalModelInitializer = (options: LocalModelInitOptions) => Promise<LocalEmbeddingModel>;

const QUERY_CACHE_MAX = 512;

let providerOverride: EmbeddingProvider | null = null;
// Local encoders are cached per resolved fastembed model id: two Mnemopi instances
// in one process configured with different local models must each load their own
// encoder instead of reusing whichever model happened to initialize first. A failed
// init evicts only that model's entry so other models' encoders stay warm.
const localModelPromises = new Map<string, Promise<LocalEmbeddingModel>>();
const readyLocalModels = new Set<string>();
let localModelInitializer: LocalModelInitializer = defaultLocalModelInitializer;
let apiCallCount = 0;
const queryCache = new LRUCache<string, Vector>({ max: QUERY_CACHE_MAX });

// Provider identity table for the cache key. Each unique `provider` object/function
// (configured via `withMnemopiRuntimeOptions`) gets a stable integer id so the cache
// scope reflects the runtime's actual embedding source. Two Mnemopi instances in the
// same process using different providers/models hash to disjoint keys and never
// collide on the same query text. `0` is the sentinel for "env-default fallback".
const providerIds = new WeakMap<object, number>();
let nextProviderId = 1;

/** The OMS CPU subprocess must not probe the GPU again after host-side fallback. */
export function cpuLocalModelInitializer(options: LocalModelInitOptions): Promise<LocalEmbeddingModel> {
	return loadLocalModel(options, openCpuEncoder);
}

export async function defaultLocalModelInitializer(options: LocalModelInitOptions): Promise<LocalEmbeddingModel> {
	const backend = process.env.MNEMOPI_EMBEDDING_BACKEND || "auto";
	if (backend === "cpu") return cpuLocalModelInitializer(options);
	if (backend === "dx12") {
		throw new Error("MNEMOPI_EMBEDDING_BACKEND=dx12 requires the OMS host; standalone Mnemopi supports Vulkan only.");
	}
	if (backend !== "auto" && backend !== "slang") throw new Error(`Unknown MNEMOPI_EMBEDDING_BACKEND: ${backend}`);
	const library = slangLibraryPath();
	if (!library) {
		if (backend === "auto") return cpuLocalModelInitializer(options);
		throw new Error("Slang compiler not found. Set SLANG_DIR to the SDK root or put slangc on PATH.");
	}

	return loadLocalModel(options, async (modelPath, pooling) => {
		try {
			return await openStandaloneGpu(library, modelPath, pooling, backend === "auto" ? options : undefined);
		} catch (error) {
			// A missing or corrupt checkpoint needs repair, not a second decoder.
			if (backend === "slang" || error instanceof OnnxDecodeError || isEnoent(error)) throw error;
			logger.warn("mnemopi: Slang init failed; using CPU", { model: options.model, error: String(error) });
			return openCpuEncoder(modelPath, pooling);
		}
	});
}

async function openStandaloneGpu(
	library: string,
	modelPath: string,
	pooling: "cls" | "mean",
	fallback: LocalModelInitOptions | undefined,
): Promise<LocalEmbeddingModel> {
	const encoder = await openSlangEncoder(library, modelPath, pooling);
	let cpu: LocalEmbeddingModel | undefined;
	let pending = Promise.resolve();
	let closed = false;
	return {
		async *embed(texts, batchSize) {
			if (closed) throw new Error("Slang encoder is closed");
			// A runner owns one set of scratch buffers. Serialize device use and
			// fallback, but never hold the queue while a consumer reads its rows.
			const result = pending.then(async () => {
				if (cpu) return cpu;
				try {
					return await encoder.embed(texts, batchSize);
				} catch (error) {
					if (!fallback || !(error instanceof SlangUnavailableError)) throw error;
					logger.warn("mnemopi: Slang device unavailable; using CPU", {
						model: fallback.model,
						error: error.message,
					});
					cpu = await cpuLocalModelInitializer(fallback);
					return cpu;
				}
			});
			pending = result.then(
				() => undefined,
				() => undefined,
			);
			const rows = await result;
			if (Array.isArray(rows)) yield rows;
			else yield* rows.embed(texts, batchSize);
		},
		async close() {
			if (closed) return;
			closed = true;
			await pending;
			encoder.close();
		},
	};
}

/** Load the local encoder, repairing a missing or undecodable graph at most once. */
async function loadLocalModel(
	options: LocalModelInitOptions,
	open: typeof openCpuEncoder,
): Promise<LocalEmbeddingModel> {
	const cacheDir = options.cacheDir ?? getFastembedCacheDir();
	const source = await ensureEmbeddingModel(options.model, cacheDir);
	try {
		return await open(source.modelPath, source.pooling);
	} catch (error) {
		if (error instanceof OnnxDecodeError) {
			// Use the resolved cache path, never a path extracted from decoder input or diagnostics.
			const modelFile = source.modelPath;
			try {
				if (!(await fsp.lstat(source.directory)).isDirectory()) throw error;
				await fsp.rename(modelFile, `${modelFile}.corrupt-${Date.now()}`);
				logger.warn("mnemopi: quarantined corrupt local embedding model; retrying init", { modelFile });
			} catch (renameError) {
				if (!isEnoent(renameError)) throw renameError;
			}
		} else if (!isEnoent(error)) {
			throw error;
		}
	}
	const repaired = await ensureEmbeddingModel(options.model, cacheDir);
	return open(repaired.modelPath, repaired.pooling);
}

function activeEmbeddingOptions() {
	return getMnemopiRuntimeOptions()?.embeddings;
}

/**
 * Compose the per-query cache key. Includes the active provider's identity, the
 * resolved model name, and the API base URL so two `Mnemopi` instances in the same
 * process that point at different providers/models never share a cached query
 * vector. Provider identity comes from `providerIds` (WeakMap-assigned integer);
 * `0` is the sentinel for "no provider configured, fall back to env defaults".
 */
function queryCacheKey(text: string): string {
	const active = activeEmbeddingOptions();
	const provider = active?.provider as object | undefined;
	let providerId = 0;
	if (provider !== undefined) {
		const existing = providerIds.get(provider);
		if (existing === undefined) {
			providerId = nextProviderId++;
			providerIds.set(provider, providerId);
		} else {
			providerId = existing;
		}
	}
	const model = defaultModel();
	const apiUrl = active?.apiUrl ?? "";
	// A batch with one cache miss may be a private source fragment, not a search query.
	return `${providerId}::${model}::${apiUrl}::${Bun.SHA256.hash(text, "hex")}`;
}

function inTestRuntime(): boolean {
	return $env.NODE_ENV === "test" || $env.BUN_ENV === "test";
}

export function embeddingsDisabled(): boolean {
	const active = activeEmbeddingOptions();
	if (active?.disabled !== undefined) {
		return active.disabled;
	}
	return $flag("MNEMOPI_NO_EMBEDDINGS");
}

/**
 * Resolved per-input character cap for {@link embed}.
 *
 * Reads (in order): the active runtime scope's `embeddings.maxInputChars`, then
 * `MNEMOPI_EMBEDDING_MAX_INPUT_CHARS`, then the bundled `8192` default. `0`
 * disables the cap entirely.
 */
function effectiveMaxInputChars(): number {
	const override = activeEmbeddingOptions()?.maxInputChars;
	if (override !== undefined) return Math.max(0, Math.trunc(override));
	const envValue = Number.parseInt($env.MNEMOPI_EMBEDDING_MAX_INPUT_CHARS ?? "", 10);
	if (Number.isFinite(envValue) && envValue >= 0) return envValue;
	return DEFAULT_INPUT_CHARS;
}

/**
 * Clip every input to {@link effectiveMaxInputChars} so a runaway retention
 * transcript can't blow past the embedding model's context window. Uses a
 * head/tail split via {@link clipToWindow} so the embedding still sees the
 * tail of the conversation (where the latest topic shifts live) and not just
 * the stale prefix. Returns the original array when no input needs trimming
 * (the common case); the new array is allocated only when at least one input
 * is oversized so we don't churn arrays for the typical short-query path
 * through `embedQuery`. Emits one debug-or-warn log per call summarizing how
 * many inputs were trimmed and by how much — silent truncation was the
 * original bug (#3126).
 */
function capInputs(texts: readonly string[]): readonly string[] {
	const max = effectiveMaxInputChars();
	if (max === 0) return texts;
	let trimmed: string[] | null = null;
	let trimmedCount = 0;
	let maxOriginalLen = 0;
	for (let i = 0; i < texts.length; i++) {
		const text = texts[i] ?? "";
		if (text.length <= max) continue;
		if (trimmed === null) trimmed = texts.slice() as string[];
		trimmed[i] = clipToWindow(text, max);
		trimmedCount++;
		if (text.length > maxOriginalLen) maxOriginalLen = text.length;
	}
	if (trimmed === null) return texts;
	logger[mnemopiDebugEnabled() ? "warn" : "debug"]("mnemopi: embedding input truncated", {
		inputCount: texts.length,
		trimmedCount,
		maxOriginalLen,
		maxInputChars: max,
	});
	return trimmed;
}

function embeddingApiKey(): ApiKey {
	const active = activeEmbeddingOptions();
	if (active?.apiKey !== undefined) {
		return active.apiKey;
	}
	return $env.MNEMOPI_EMBEDDING_API_KEY || $env.OPENROUTER_API_KEY || $env.OPENAI_API_KEY || "";
}

/** A resolver always counts as configured; a static key only when non-empty. */
function embeddingKeyConfigured(key: ApiKey = embeddingApiKey()): boolean {
	return typeof key === "function" || key !== "";
}

function embeddingBaseUrl(): string {
	const active = activeEmbeddingOptions();
	if (active?.apiUrl !== undefined) {
		return active.apiUrl;
	}
	return $env.MNEMOPI_EMBEDDING_API_URL || $env.OPENROUTER_BASE_URL || "https://openrouter.ai/api/v1";
}

function defaultModel(): string {
	const active = activeEmbeddingOptions();
	if (active?.model !== undefined) {
		return active.model;
	}
	return $env.MNEMOPI_EMBEDDING_MODEL || "BAAI/bge-small-en-v1.5";
}

/**
 * Resolve the embedding model name for the currently active runtime scope.
 *
 * Reads (in order): the active provider's `model` from `withMnemopiRuntimeOptions`,
 * the `MNEMOPI_EMBEDDING_MODEL` env var, then the bundled default. Stored
 * alongside each row in `memory_embeddings.model` so migrations can re-embed when
 * the active model changes.
 */
export function currentEmbeddingModel(): string {
	return defaultModel();
}

export function isApiModel(modelName: string): boolean {
	if (
		modelName.startsWith("openai/") ||
		modelName.includes("text-embedding") ||
		modelName.startsWith("text-embedding")
	) {
		return true;
	}
	const active = activeEmbeddingOptions();
	const baseUrl = active?.apiUrl ?? ($env.MNEMOPI_EMBEDDING_API_URL || $env.OPENROUTER_BASE_URL);
	if (baseUrl !== undefined && baseUrl !== "" && !hostMatchesUrl(baseUrl, "openrouter")) {
		return true;
	}
	return $flag("MNEMOPI_EMBEDDINGS_VIA_API");
}

const MODEL_DIMS: Record<string, number> = {
	"BAAI/bge-small-en-v1.5": 384,
	"BAAI/bge-base-en-v1.5": 768,
	"BAAI/bge-large-en-v1.5": 1024,
	"BAAI/bge-small-zh-v1.5": 512,
	"BAAI/bge-base-zh-v1.5": 768,
	"BAAI/bge-large-zh-v1.5": 1024,
	"intfloat/multilingual-e5-small": 384,
	"intfloat/multilingual-e5-base": 768,
	"intfloat/multilingual-e5-large": 1024,
	"BAAI/bge-m3": 1024,
	"BAAI/bge-multilingual-gemma2": 3584,
	"openai/text-embedding-3-small": 1536,
	"openai/text-embedding-3-large": 3072,
	"text-embedding-3-small": 1536,
	"text-embedding-3-large": 3072,
	"jina-embeddings-v5-omni-nano": 768,
	"jina-embeddings-v5-omni-small": 1024,
};
export function embeddingDimFor(modelName: string): number {
	const override = Number.parseInt($env.MNEMOPI_EMBEDDING_DIM ?? "", 10);
	if (Number.isFinite(override)) {
		return override;
	}
	return MODEL_DIMS[modelName] ?? 384;
}

/** Drain an embedding stream into a `Float32Array` matrix. */
async function collectMatrix(batches: EmbeddingOutput): Promise<EmbeddingMatrix> {
	const rows: Vector[] = [];
	for await (const batch of batches) {
		withLoopPhase("mnemopi.embed", () => {
			for (const row of batch) {
				rows.push(new Float32Array(row));
			}
		});
	}
	return rows;
}

const KNOWN_MODEL_NAMES: Record<string, StandardEmbeddingModel> = {
	"BAAI/bge-small-en-v1.5": "fast-bge-small-en-v1.5",
	"BAAI/bge-base-en-v1.5": "fast-bge-base-en-v1.5",
	"BAAI/bge-small-en": "fast-bge-small-en",
	"BAAI/bge-base-en": "fast-bge-base-en",
	"BAAI/bge-small-zh-v1.5": "fast-bge-small-zh-v1.5",
	"intfloat/multilingual-e5-large": "fast-multilingual-e5-large",
	"sentence-transformers/all-MiniLM-L6-v2": "fast-all-MiniLM-L6-v2",
};
/** The local cache ID for a configured model name, or `null` for an unsupported model. */
export function fastembedModelName(modelName: string): StandardEmbeddingModel | null {
	return Object.hasOwn(KNOWN_MODEL_NAMES, modelName) ? KNOWN_MODEL_NAMES[modelName] : null;
}

async function getLocalModel(): Promise<LocalEmbeddingModel | null> {
	const configuredModel = defaultModel();
	if (isApiModel(configuredModel) || embeddingsDisabled() || inTestRuntime()) {
		return null;
	}

	const modelName = fastembedModelName(configuredModel);
	if (modelName === null || activeEmbeddingOptions()?.allowLocal?.() === false) {
		return null;
	}
	if (activeEmbeddingOptions()?.allowLocalLoad?.() === false && !readyLocalModels.has(modelName)) return null;
	const cached = localModelPromises.get(modelName);
	if (cached !== undefined) {
		return cached;
	}

	const cacheDir = getFastembedCacheDir();
	const loading = localModelInitializer({
		model: modelName,
		cacheDir,
		showDownloadProgress: false,
	});
	localModelPromises.set(modelName, loading);
	try {
		const model = await loading;
		if (localModelPromises.get(modelName) === loading) readyLocalModels.add(modelName);
		return model;
	} catch (error) {
		logger[mnemopiDebugEnabled() ? "warn" : "debug"]("mnemopi: local embedding model failed to load", {
			model: modelName,
			error: String(error),
		});
		if (localModelPromises.get(modelName) === loading) localModelPromises.delete(modelName);
		return null;
	}
}

const DEFAULT_EMBEDDING_BATCH_SIZE = 64;

/**
 * Max texts per `/embeddings` request. Some hosted providers cap the inputs per
 * request (DashScope: 10), and a rejected request fails the whole call. Reads the
 * runtime scope's `embeddings.batchSize`, then `MNEMOPI_EMBEDDING_BATCH_SIZE`, then 64.
 */
function embeddingBatchSize(): number {
	return (
		positiveBatchSize(activeEmbeddingOptions()?.batchSize) ??
		positiveBatchSize(Number.parseInt($env.MNEMOPI_EMBEDDING_BATCH_SIZE ?? "", 10)) ??
		DEFAULT_EMBEDDING_BATCH_SIZE
	);
}

/** Floors a configured size to a whole request cap; undefined unless it is at least 1. */
function positiveBatchSize(value: number | undefined): number | undefined {
	if (value === undefined || !Number.isFinite(value)) return undefined;
	const size = Math.floor(value);
	return size >= 1 ? size : undefined;
}

// Same level policy as the local-model failures: debug, or warn when runtime debug is on.
function logEmbeddingRejection(status: number, body: string): void {
	logger[mnemopiDebugEnabled() ? "warn" : "debug"]("mnemopi embedding request rejected", {
		status,
		body: body.slice(0, 300),
	});
}

async function embedApi(texts: readonly string[]): Promise<EmbeddingMatrix | null> {
	const size = embeddingBatchSize();
	if (texts.length <= size) {
		return embedApiBatch(texts);
	}
	const matrix: EmbeddingMatrix = [];
	for (let offset = 0; offset < texts.length; offset += size) {
		const part = await embedApiBatch(texts.slice(offset, offset + size));
		if (part === null) {
			return null;
		}
		matrix.push(...part);
	}
	return matrix;
}

async function embedApiBatch(texts: readonly string[]): Promise<EmbeddingMatrix | null> {
	const baseUrl = embeddingBaseUrl();
	const allowRemote = activeEmbeddingOptions()?.allowRemote;
	if (allowRemote?.(baseUrl) === false) return null;
	const isCustom = !hostMatchesUrl(baseUrl, "openrouter");
	const apiKey = embeddingApiKey();
	if (!isCustom && !embeddingKeyConfigured(apiKey)) {
		return null;
	}

	const body = JSON.stringify({ model: defaultModel(), input: texts });
	try {
		// withAuth re-resolves the key on 401 (force-refresh, then sibling
		// rotation) when `apiKey` is a resolver. The 429 backoff stays inside
		// the attempt via fetchWithRetry. An empty static key attempts without
		// an Authorization header (local/proxy setups).
		const response = await withAuth(apiKey, async key => {
			const headers: Record<string, string> = {
				"Content-Type": "application/json",
				...getOpenRouterHeaders(),
			};
			if (key !== "") {
				headers.Authorization = `Bearer ${key}`;
			}
			const res = await fetchWithRetry(`${baseUrl.replace(/\/+$/, "")}/embeddings`, {
				method: "POST",
				headers,
				body,
				signal: AbortSignal.timeout(30000),
				maxAttempts: 3,
				defaultDelayMs: attempt => 2 ** attempt * 1000,
				fetch: (input, init) => {
					if (allowRemote?.(baseUrl) === false) throw new Error("Remote embedding provider is not allowed");
					return fetch(input, init);
				},
			});
			if (res.status === 401) {
				// Keep the provider's denial text: the log can only show what the error carries.
				const detail = (await res.text().catch(() => "")).trim();
				throw new ProviderHttpError(detail || "mnemopi embedding request unauthorized (401)", 401, {
					headers: res.headers,
				});
			}
			return res;
		});
		if (!response.ok) {
			logEmbeddingRejection(response.status, await response.text().catch(() => ""));
			return null;
		}
		const data = (await response.json()) as { data?: Array<{ embedding: number[] }> };
		return withLoopPhase("mnemopi.embed", () => {
			const { data: rows } = data;
			// A short or long matrix would stamp vectors onto the wrong memories.
			if (rows === undefined || rows.length !== texts.length) {
				return null;
			}
			apiCallCount += 1;
			return rows.map(row => new Float32Array(row.embedding));
		});
	} catch (error) {
		const status = extractHttpStatusFromError(error);
		if (status === undefined) {
			logger.debug("mnemopi embedding request failed", { error: String(error) });
		} else {
			logEmbeddingRejection(status, error instanceof Error ? error.message : "");
		}
		return null;
	}
}

async function providerAvailable(provider: EmbeddingProvider): Promise<boolean> {
	if (provider.available === undefined) {
		return true;
	}
	try {
		return await provider.available();
	} catch {
		return false;
	}
}

export function setEmbeddingProviderForTests(provider: EmbeddingProvider | null | undefined): void {
	providerOverride = provider ?? null;
	queryCache.clear();
}

export const setEmbeddingProvider = setEmbeddingProviderForTests;

export function setLocalModelInitializerForTests(initializer: LocalModelInitializer | null | undefined): void {
	localModelInitializer = initializer ?? defaultLocalModelInitializer;
	// Include loads that have not settled yet: a reset can race GPU startup.
	for (const loading of localModelPromises.values()) {
		void loading
			.then(
				model => model.close?.(),
				() => undefined,
			)
			.catch(error => logger.warn("mnemopi: local encoder cleanup failed", { error: String(error) }));
	}
	localModelPromises.clear();
	readyLocalModels.clear();
	queryCache.clear();
}

/**
 * Override the function used to construct the local model the next time `embed()`
 * is called. Hosts can route loading and inference through a dedicated worker
 * to avoid blocking the main event loop. Same wipe semantics as the
 * `*ForTests` form: clears the cached model promise and the query cache so
 * subsequent embeds run through the new initializer immediately.
 */
export const setLocalModelInitializer = setLocalModelInitializerForTests;

export function resetEmbeddingProviderForTests(): void {
	providerOverride = null;
	setLocalModelInitializerForTests(null);
	apiCallCount = 0;
}

export const resetEmbeddingStateForTests = resetEmbeddingProviderForTests;

export async function available(): Promise<boolean> {
	if (embeddingsDisabled()) {
		return false;
	}
	const active = activeEmbeddingOptions();
	const activeProvider = resolveEmbeddingProvider(active?.provider);
	if (activeProvider !== undefined) {
		return active?.allowRemote?.("") === false ? false : providerAvailable(activeProvider);
	}
	if (providerOverride !== null) {
		return active?.allowRemote?.("") === false ? false : providerAvailable(providerOverride);
	}
	if (isApiModel(defaultModel())) {
		if (active?.allowRemote?.(embeddingBaseUrl()) === false) return false;
		const baseUrl = active?.apiUrl ?? ($env.MNEMOPI_EMBEDDING_API_URL || $env.OPENROUTER_BASE_URL);
		if (baseUrl !== undefined && baseUrl !== "" && !hostMatchesUrl(baseUrl, "openrouter")) {
			return true;
		}
		return embeddingKeyConfigured();
	}
	if (inTestRuntime() || active?.allowLocal?.() === false) {
		return false;
	}
	const model = fastembedModelName(defaultModel());
	return model !== null && (active?.allowLocalLoad?.() !== false || readyLocalModels.has(model));
}

export function availableApi(): boolean {
	return embeddingKeyConfigured();
}

export async function embedQuery(text: string): Promise<Vector | null> {
	if (text === "" || embeddingsDisabled()) {
		return null;
	}
	const key = queryCacheKey(text);
	const cached = queryCache.get(key);
	if (cached !== undefined) {
		return cached;
	}
	const vectors = await embed([text]);
	const vector = vectors?.[0] ?? null;
	if (vector !== null) {
		queryCache.set(key, vector);
	}
	return vector;
}

export async function embed(texts: readonly string[]): Promise<EmbeddingMatrix | null> {
	if (texts.length === 0 || embeddingsDisabled()) {
		return null;
	}
	texts = capInputs(texts);
	const options = activeEmbeddingOptions();
	const activeProvider = resolveEmbeddingProvider(options?.provider);
	if (activeProvider !== undefined) {
		if (options?.allowRemote?.("") === false) return null;
		try {
			return await collectMatrix(await activeProvider.embed(texts));
		} catch {
			return null;
		}
	}
	if (providerOverride !== null) {
		if (options?.allowRemote?.("") === false) return null;
		try {
			return await collectMatrix(await providerOverride.embed(texts));
		} catch {
			return null;
		}
	}
	if (isApiModel(defaultModel())) {
		return embedApi(texts);
	}
	const key = texts.length === 1 ? queryCacheKey(texts[0] ?? "") : undefined;
	if (key !== undefined) {
		const cached = queryCache.get(key);
		if (cached !== undefined) {
			return [cached];
		}
	}
	const model = await getLocalModel();
	if (model === null || activeEmbeddingOptions()?.allowLocal?.() === false) {
		return null;
	}
	try {
		const vectors = await withLoopPhase("mnemopi.embed", () => collectMatrix(model.embed([...texts])));
		if (key !== undefined && vectors.length === 1) {
			const vector = vectors[0];
			if (vector !== undefined) {
				queryCache.set(key, vector);
			}
		}
		return vectors;
	} catch (error) {
		logger[mnemopiDebugEnabled() ? "warn" : "debug"]("mnemopi: local embedding failed", {
			textCount: texts.length,
			error: String(error),
		});
		return null;
	}
}

export function getEmbeddingApiCallCountForTests(): number {
	return apiCallCount;
}

export const DEFAULT_MODEL = defaultModel();
export const EMBEDDING_DIM = embeddingDimFor(DEFAULT_MODEL);
