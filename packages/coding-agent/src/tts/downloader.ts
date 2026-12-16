import * as path from "node:path";
import { getTinyModelsCacheDir } from "@oh-my-soup/pi-utils";
import { getTtsLocalModelSpec, KOKORO_WEIGHTS, kokoroVoiceFile } from "./models";
import { phonemizerEntry } from "./runtime";
import { ttsClient } from "./tts-client";

export interface TtsDownloadProgress {
	stage: string;
	/** Integer 0–100 download percent when known. */
	percent?: number;
}

/** Setup is complete only when every selectable voice works offline. */
export async function isTtsModelCached(modelKey: string): Promise<boolean> {
	const spec = getTtsLocalModelSpec(modelKey);
	if (!spec || !phonemizerEntry()) return false;
	const dir = path.join(getTinyModelsCacheDir(), spec.repo);
	const files = ["config.json", KOKORO_WEIGHTS, ...spec.voices.map(voice => kokoroVoiceFile(voice.id))];
	const cached = await Promise.all(files.map(file => Bun.file(path.join(dir, file)).exists()));
	return cached.every(Boolean);
}

/**
 * Cache all speech assets and warm the worker, reporting progress for each file.
 * A `done` event completes just one download; only `ready` completes the model.
 */
export async function downloadTtsModel(
	modelKey: string,
	onProgress?: (progress: TtsDownloadProgress) => void,
	signal?: AbortSignal,
): Promise<boolean> {
	const spec = getTtsLocalModelSpec(modelKey);
	if (!spec) return false;
	onProgress?.({ stage: `Preparing ${spec.label}...` });
	return ttsClient.downloadModel(spec.key, {
		signal,
		onProgress: event => {
			if (event.status === "ready") {
				onProgress?.({ stage: `${spec.label} ready`, percent: 100 });
				return;
			}
			if (event.status === "done") return;
			const percent =
				typeof event.total === "number" && event.total > 0 && typeof event.loaded === "number"
					? Math.round((event.loaded / event.total) * 100)
					: typeof event.progress === "number"
						? Math.round(event.progress)
						: undefined;
			const stage = event.file ? `Downloading ${spec.label}: ${event.file}` : `Installing ${event.name}`;
			onProgress?.({ stage, percent });
		},
	});
}
