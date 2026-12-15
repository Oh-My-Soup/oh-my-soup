import * as fs from "node:fs/promises";
import * as path from "node:path";
import {
	type FastembedModelCache,
	isFastembedModelCached,
	resolveFastembedModel,
} from "@oh-my-soup/pi-mnemopi/core/fastembed-model-cache";
import { getFastembedCacheDir, withFileLock } from "@oh-my-soup/pi-utils";
import { replaceFileWithRetry } from "../utils/atomic-file";
import { downloadFile } from "../utils/tools-manager";
import { slangLibraryPath } from "./slang-path";
import encoder from "./encoder.slang" with { type: "text" };

const DOWNLOAD_TIMEOUT_MS = 30 * 60_000;

/** Fill the FastEmbed cache directly, without importing ORT or starting a CPU worker. */
async function downloadMissingFiles(source: FastembedModelCache): Promise<void> {
	const base = (process.env.HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");
	await fs.mkdir(source.directory, { recursive: true });
	await withFileLock(
		`${source.directory}.install`,
		async () => {
			for (const name of source.files) {
				const target = path.join(source.directory, name);
				if (await Bun.file(target).exists()) continue;
				const part = `${target}.slang.part`;
				try {
					await downloadFile(`${base}/${source.repo}/resolve/main/${name}`, part, {
						timeoutMs: DOWNLOAD_TIMEOUT_MS,
					});
					await replaceFileWithRetry(part, target);
				} catch (error) {
					await fs.rm(part, { force: true });
					throw error;
				}
			}
		},
		{ retries: DOWNLOAD_TIMEOUT_MS / 1_000, retryDelayMs: 1_000 },
	);
}

/** Keep shader source in the OMS binary and pass it directly to the native Slang compiler. */
export async function openSlangModel(model: string, cacheDir: string | undefined) {
	const library = slangLibraryPath();
	if (!library) throw new Error("Slang compiler not found. Set SLANG_DIR to the SDK root or put slangc on PATH.");
	const root = cacheDir ?? getFastembedCacheDir();
	const source = resolveFastembedModel(model, root);
	if (!source) throw new Error(`Unknown FastEmbed model: ${model}`);
	if (!(await isFastembedModelCached(model, root))) await downloadMissingFiles(source);
	return { library, shader: encoder, modelPath: source.modelPath, pooling: source.pooling };
}
