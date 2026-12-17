/**
 * On-disk checkpoints of the Phonon TTS models: `<tiny-models>/tts/<key>/`,
 * filled with the model's pinned files by {@link installPinnedHubFiles}. The
 * TTS worker installs on first load; `oms setup speech` drives the same path
 * through the worker's `download` request.
 */
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { getTinyModelsCacheDir, logger } from "@oh-my-soup/pi-utils";
import { installPinnedHubFiles, type PinnedHubFileProgress } from "../downloads/pinned-hub-files";
import type { PhononTtsModelSpec } from "./models";

/** Directory `PhononTts.load` reads a model's checkpoint from. */
export function getTtsModelDir(spec: PhononTtsModelSpec): string {
	return path.join(getTinyModelsCacheDir(), "tts", spec.key);
}

/**
 * Caches of the retired ONNX Kokoro backend: its transformers.js weights and
 * the `kokoro-js` side runtime. The rest of `tts-runtime/` holds the phonemizer
 * runtime the current Kokoro kernels use, so it stays.
 */
function obsoleteTtsCaches(): string[] {
	const tinyModels = getTinyModelsCacheDir();
	return [
		path.join(tinyModels, "onnx-community", "Kokoro-82M-v1.0-ONNX"),
		path.join(tinyModels, "onnx-community_Kokoro-82M-v1.0-ONNX"),
		path.join(path.dirname(tinyModels), "tts-runtime", "kokoro-1.2.1"),
	];
}

/**
 * Ensure `spec`'s checkpoint is installed and verified, then drop the
 * obsolete ONNX Kokoro caches, and return the model directory.
 *
 * @throws when a download fails or a file does not match its pinned digest.
 */
export async function ensureTtsCheckpoint(
	spec: PhononTtsModelSpec,
	onProgress?: (progress: PinnedHubFileProgress) => void,
): Promise<string> {
	const dir = getTtsModelDir(spec);
	await installPinnedHubFiles(dir, spec.files, { onProgress });
	for (const obsolete of obsoleteTtsCaches()) {
		await fs.rm(obsolete, { recursive: true, force: true }).catch((error: unknown) => {
			logger.debug("tts: could not remove obsolete cache", { path: obsolete, error: String(error) });
		});
	}
	return dir;
}
