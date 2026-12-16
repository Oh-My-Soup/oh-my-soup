import { createRequire } from "node:module";
import * as path from "node:path";
import { ensureRuntimeInstalled, getTinyModelsCacheDir, resolveRuntimeModule } from "@oh-my-soup/pi-utils";
import type { ModelProgress } from "../inference/checkpoint";

const PHONEMIZER_VERSION = "1.2.1";

export type Phonemize = (text: string, language: "en" | "en-us") => Promise<string[]>;

function phonemizerDir(): string {
	return path.join(path.dirname(getTinyModelsCacheDir()), "tts-runtime", `phonemizer-${PHONEMIZER_VERSION}`);
}

export function phonemizerEntry(): string | null {
	return resolveRuntimeModule(path.join(phonemizerDir(), "node_modules"), "phonemizer");
}

/** Keep the embedded eSpeak NG engine out of the CLI bundle; it only converts text to IPA. */
export async function loadPhonemizer(progress?: ModelProgress): Promise<Phonemize> {
	const runtimeDir = await ensureRuntimeInstalled({
		runtimeDir: phonemizerDir(),
		install: { dependencies: { phonemizer: PHONEMIZER_VERSION } },
		onPhase: status => progress?.({ status, name: `phonemizer@${PHONEMIZER_VERSION}` }),
	});
	const entry = phonemizerEntry();
	if (!entry) throw new Error(`Unable to resolve phonemizer in ${runtimeDir}`);
	// The CJS entry is self-contained; compiled Bun needs an absolute path, not a global resolver patch.
	const { phonemize }: { phonemize: Phonemize } = createRequire(entry)(entry);
	return phonemize;
}
