import * as fs from "node:fs/promises";
import * as path from "node:path";
import { getTinyModelsCacheDir } from "@oh-my-soup/pi-utils";
import { sttClient } from "./asr-client";
import type { SttProgressStatus } from "./asr-protocol";
import { resolveSttModelSpec } from "./models";

export interface DownloadProgress {
	stage: string;
	percent?: number;
}

export interface EnsureOptions {
	modelId?: string;
	signal?: AbortSignal;
	onProgress?: (progress: DownloadProgress) => void;
}

const WHISPER_FILES = [
	"config.json",
	"generation_config.json",
	"tokenizer.json",
	"tokenizer_config.json",
	"model.safetensors",
];

/**
 * Real-progress event for a speech-model download, surfaced to UI callers.
 * `percent` is an integer 0–100 aggregated across model files seen so far.
 */
export interface SttDownloadProgress {
	status: SttProgressStatus;
	/** Integer 0–100 aggregated across files. */
	percent: number;
	/** Bytes downloaded so far across all files. */
	loaded: number;
	/** Total bytes across all files seen so far. */
	total: number;
	/** The file currently downloading, when known. */
	file?: string;
	repo: string;
	label: string;
}

/** Only completed, nonempty checkpoint files count; ignore interrupted downloads. */
export async function isSttModelCached(key: string): Promise<boolean> {
	const spec = resolveSttModelSpec(key);
	const repoDir = path.join(getTinyModelsCacheDir(), spec.repo);
	const files = spec.engine === "transducer" ? Object.values(spec.files) : WHISPER_FILES;
	try {
		for (const file of files) {
			const stat = await fs.stat(path.join(repoDir, file));
			if (!stat.isFile() || stat.size === 0) return false;
		}
		return true;
	} catch {
		return false;
	}
}

/**
 * Download (or warm from cache) the selected local speech model via the speech
 * worker, resolving once the model is fully present and loaded. Streams real
 * Hub progress with an aggregated integer percent. Rejects if the worker cannot
 * obtain the model. Safe to call non-interactively.
 */
export async function downloadSttModel(
	key: string,
	onProgress?: (progress: SttDownloadProgress) => void,
	options?: { signal?: AbortSignal },
): Promise<void> {
	const spec = resolveSttModelSpec(key);
	const files = new Map<string, { loaded: number; total: number }>();
	const result = await sttClient.downloadModel(spec.key, {
		signal: options?.signal,
		onProgress: event => {
			if ((event.status === "progress" || event.status === "progress_total") && event.file) {
				if (typeof event.loaded === "number" && typeof event.total === "number" && event.total > 0) {
					files.set(event.file, { loaded: event.loaded, total: event.total });
				}
			}
			let loaded = 0;
			let total = 0;
			for (const file of files.values()) {
				loaded += file.loaded;
				total += file.total;
			}
			// `done` is per file; only `ready` means all model files are loaded.
			const percent =
				event.status === "ready" ? 100 : total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 0;
			onProgress?.({
				status: event.status,
				percent,
				loaded,
				total,
				file: event.file,
				repo: spec.repo,
				label: spec.label,
			});
		},
	});
	if (!result.ok) {
		const detail = result.error ? `: ${result.error}` : ". Check your network connection.";
		throw new Error(`Failed to download speech model (${spec.repo})${detail}`);
	}
	if (!(await isSttModelCached(spec.key))) {
		throw new Error(`Speech model download finished without required files (${spec.repo}).`);
	}
}

// ── Public API ─────────────────────────────────────────────────────

export async function ensureSTTDependencies(options?: EnsureOptions): Promise<void> {
	await downloadSttModel(
		resolveSttModelSpec(options?.modelId).key,
		progress => {
			const stage =
				progress.status === "ready"
					? `Speech model ${progress.label} ready`
					: `Downloading speech model ${progress.label}`;
			options?.onProgress?.({ stage, percent: progress.percent });
		},
		{ signal: options?.signal },
	);
}
