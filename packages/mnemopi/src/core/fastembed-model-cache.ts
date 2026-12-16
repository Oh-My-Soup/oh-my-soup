import { createWriteStream } from "node:fs";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { pipeline } from "node:stream/promises";
import { $env, $flag, fetchWithRetry, getFastembedCacheDir, withFileLock } from "@oh-my-soup/pi-utils";

/** Preserve the model IDs and on-disk layout of existing FastEmbed caches. */
interface FastembedSource {
	repo: string;
	/** Primary ONNX graph followed by any external tensor files. */
	files: readonly [string, ...string[]];
	pooling?: "cls" | "mean";
}

const FASTEMBED_MODEL_SOURCES = {
	"fast-all-MiniLM-L6-v2": { repo: "Qdrant/all-MiniLM-L6-v2-onnx", files: ["model.onnx"], pooling: "mean" },
	"fast-bge-base-en": { repo: "Qdrant/fast-bge-base-en", files: ["model_optimized.onnx"] },
	"fast-bge-base-en-v1.5": { repo: "Qdrant/bge-base-en-v1.5-onnx-Q", files: ["model_optimized.onnx"] },
	"fast-bge-small-en": { repo: "Qdrant/bge-small-en", files: ["model_optimized.onnx"] },
	"fast-bge-small-en-v1.5": { repo: "Qdrant/bge-small-en-v1.5-onnx-Q", files: ["model_optimized.onnx"] },
	"fast-bge-small-zh-v1.5": { repo: "Qdrant/bge-small-zh-v1.5", files: ["model_optimized.onnx"] },
	"fast-multilingual-e5-large": {
		repo: "Qdrant/multilingual-e5-large-onnx",
		files: ["model.onnx", "model.onnx_data"],
		pooling: "mean",
	},
} satisfies Record<string, FastembedSource>;

export type EmbeddingModelId = keyof typeof FASTEMBED_MODEL_SOURCES;

const FASTEMBED_TOKENIZER_FILES = [
	"tokenizer.json",
	"tokenizer_config.json",
	"config.json",
	"special_tokens_map.json",
] as const;

/** Complete on-disk model, including the tokenizer sidecars needed for inference. */
export interface FastembedModelCache {
	repo: string;
	directory: string;
	files: readonly string[];
	modelPath: string;
	pooling: "cls" | "mean";
}

/** Resolve a supported model ID without touching the filesystem. */
export function resolveFastembedModel(model: string, cacheDir: string): FastembedModelCache | undefined {
	if (!Object.hasOwn(FASTEMBED_MODEL_SOURCES, model)) return undefined;
	const source: FastembedSource = FASTEMBED_MODEL_SOURCES[model as EmbeddingModelId];
	const directory = path.resolve(cacheDir, source.repo.replace("/", "_"));
	return {
		repo: source.repo,
		directory,
		files: [...source.files, ...FASTEMBED_TOKENIZER_FILES],
		modelPath: path.join(directory, source.files[0]),
		pooling: source.pooling ?? "cls",
	};
}

/** The host uses this to decide whether initialization shows download activity. */
export async function isFastembedModelCached(model: string, cacheDir: string): Promise<boolean> {
	const source = resolveFastembedModel(model, cacheDir);
	return source !== undefined && (await cacheComplete(source));
}

async function cacheComplete(source: FastembedModelCache): Promise<boolean> {
	const files = await Promise.all(source.files.map(name => Bun.file(path.join(source.directory, name)).exists()));
	return files.every(Boolean);
}

const DOWNLOAD_TIMEOUT_MS = 30 * 60_000;

/** CPU and GPU workers share a lock and publish only complete files. */
export async function ensureEmbeddingModel(
	model: string,
	cacheDir = getFastembedCacheDir(),
): Promise<FastembedModelCache> {
	const source = resolveFastembedModel(model, cacheDir);
	if (!source) throw new Error(`Unknown local embedding model: ${model}`);
	if (await cacheComplete(source)) return source;
	if ($flag("HF_HUB_OFFLINE") || $flag("TRANSFORMERS_OFFLINE")) {
		throw new Error(`Local embedding model ${model} is not fully cached and downloads are disabled offline`);
	}
	const base = ($env.HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");
	await fs.mkdir(source.directory, { recursive: true });
	await withFileLock(
		`${source.directory}.install`,
		async () => {
			if (!(await fs.lstat(source.directory)).isDirectory()) {
				throw new Error(`Not a local embedding cache directory: ${source.directory}`);
			}
			for (const name of source.files) {
				const target = path.join(source.directory, name);
				if (await Bun.file(target).exists()) continue;
				const response = await fetchWithRetry(`${base}/${source.repo}/resolve/main/${name}`, {
					signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
				});
				if (response.status !== 200 || !response.body) {
					await response.body?.cancel();
					throw new Error(`Failed to download ${source.repo}/${name}: HTTP ${response.status}`);
				}
				const part = `${target}.${crypto.randomUUID()}.part`;
				try {
					const sink = createWriteStream(part, { flags: "wx" });
					await pipeline(response.body, sink);
					const written = sink.bytesWritten;
					const size = response.headers.get("content-length");
					if (!written || (size && !response.headers.has("content-encoding") && written !== Number(size))) {
						throw new Error(`Incomplete download of ${source.repo}/${name}`);
					}
					await fs.rename(part, target);
				} catch (error) {
					await fs.rm(part, { force: true });
					throw error;
				}
			}
		},
		{ retries: DOWNLOAD_TIMEOUT_MS / 1_000, retryDelayMs: 1_000 },
	);
	return source;
}
