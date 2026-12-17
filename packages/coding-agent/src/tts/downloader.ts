import * as path from "node:path";
import { getTinyModelsCacheDir } from "@oh-my-soup/pi-utils";
import { pinnedHubFilesReady } from "../downloads/pinned-hub-files";
import { getTtsModelDir } from "./checkpoint";
import { getTtsLocalModelSpec, KOKORO_WEIGHTS, kokoroVoiceFile } from "./models";
import { phonemizerEntry } from "./runtime";
import type { TtsProgressEvent } from "./tts-protocol";
import { ttsClient } from "./tts-client";

export interface TtsDownloadProgress {
	stage: string;
	/** Integer 0–100 download percent when known. */
	percent?: number;
}

/**
 * Whether the selected local TTS model works offline: for Kokoro, the
 * phonemizer runtime, the checkpoint and every selectable voice; for Phonon,
 * its pinned checkpoint installed and verified.
 */
export async function isTtsModelCached(modelKey: string): Promise<boolean> {
	const spec = getTtsLocalModelSpec(modelKey);
	if (!spec) return false;
	if (spec.engine === "phonon") return pinnedHubFilesReady(getTtsModelDir(spec), spec.files);
	if (!phonemizerEntry()) return false;
	const dir = path.join(getTinyModelsCacheDir(), spec.repo);
	const files = ["config.json", KOKORO_WEIGHTS, ...spec.voices.map(voice => kokoroVoiceFile(voice.id))];
	const cached = await Promise.all(files.map(file => Bun.file(path.join(dir, file)).exists()));
	return cached.every(Boolean);
}

/**
 * Ensure the selected local TTS model is installed and warm in the worker,
 * reporting progress per file (Kokoro) or across every checkpoint file
 * (Phonon). A `done` event completes just one download; only `ready`
 * completes the model. Returns `false` if the worker is unavailable or the
 * download failed.
 */
export async function downloadTtsModel(
	modelKey: string,
	onProgress?: (progress: TtsDownloadProgress) => void,
	signal?: AbortSignal,
): Promise<boolean> {
	const spec = getTtsLocalModelSpec(modelKey);
	if (!spec) return false;
	let report: (event: TtsProgressEvent) => void;
	if (spec.engine === "phonon") {
		const totalBytes = spec.files.reduce((sum, file) => sum + file.size, 0);
		const fileBytes = new Map<string, number>();
		report = event => {
			if (event.file === undefined || event.loaded === undefined) return;
			fileBytes.set(event.file, event.loaded);
			let loaded = 0;
			for (const bytes of fileBytes.values()) loaded += bytes;
			onProgress?.({ stage: `Downloading ${spec.label}`, percent: Math.round((loaded / totalBytes) * 100) });
		};
	} else {
		report = event => {
			if (event.status === "done") return;
			const percent =
				typeof event.total === "number" && event.total > 0 && typeof event.loaded === "number"
					? Math.round((event.loaded / event.total) * 100)
					: typeof event.progress === "number"
						? Math.round(event.progress)
						: undefined;
			const stage = event.file ? `Downloading ${spec.label}: ${event.file}` : `Installing ${event.name}`;
			onProgress?.({ stage, percent });
		};
	}
	onProgress?.({ stage: `Preparing ${spec.label}...` });
	return ttsClient.downloadModel(spec.key, {
		signal,
		onProgress: event => {
			if (event.status === "ready") {
				onProgress?.({ stage: `${spec.label} ready`, percent: 100 });
				return;
			}
			report(event);
		},
	});
}
