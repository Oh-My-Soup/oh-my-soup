/**
 * An embed worker that never answers `init` (a hung native load or a stalled install) must not hold
 * the caller forever: the first turn's memory recall and the shutdown consolidation both await this
 * load. The caller gets no model at the deadline and falls back to keyword-only memory.
 */
import { afterEach, expect, it } from "bun:test";
import { TempDir } from "@oh-my-soup/pi-utils";
import { MnemopiEmbedClient, type MnemopiEmbedWorkerHandle } from "../src/mnemopi/embed-client";

const MODEL = "fast-bge-base-en-v1.5";

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
	for (const cleanup of cleanups.splice(0)) await cleanup();
});

/** A client whose workers accept every message and never reply, with a 50ms init deadline. */
function wedgedClient(): { client: MnemopiEmbedClient; spawned: MnemopiEmbedWorkerHandle[]; cacheDir: string } {
	const spawned: MnemopiEmbedWorkerHandle[] = [];
	const client = new MnemopiEmbedClient(
		() => {
			const handle: MnemopiEmbedWorkerHandle = {
				send() {},
				onMessage: () => () => {},
				onError: () => () => {},
				terminate: async () => {},
				ref() {},
				unref() {},
			};
			spawned.push(handle);
			return handle;
		},
		undefined,
		undefined,
		50,
	);
	const dir = TempDir.createSync("@mnemopi-embed-init-");
	cleanups.push(async () => {
		await client.terminate();
		dir.removeSync();
	});
	return { client, spawned, cacheDir: dir.path() };
}

it("gives up on a model load whose worker never reports ready instead of waiting forever", async () => {
	const { client, spawned, cacheDir } = wedgedClient();

	expect(await client.initialize(MODEL, cacheDir)).toBeNull();
	expect(spawned).toHaveLength(1);
});

it("retries a timed-out model load on a fresh worker instead of the wedged one", async () => {
	const { client, spawned, cacheDir } = wedgedClient();

	expect(await client.initialize(MODEL, cacheDir)).toBeNull();
	expect(spawned).toHaveLength(1);

	// The retry must not reuse the wedged init: it spawns its own worker.
	expect(await client.initialize(MODEL, cacheDir)).toBeNull();
	expect(spawned).toHaveLength(2);
});
