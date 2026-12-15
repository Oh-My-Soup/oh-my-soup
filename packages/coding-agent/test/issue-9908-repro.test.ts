/**
 * Regression for https://github.com/can1357/oh-my-pi/issues/9908
 *
 * Sessions in one process must share the live model worker; idle eviction
 * must release even the last one. Probe real Slang threads without requiring
 * a native bridge, GPU support, network access or model weights.
 */
import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import { createSlangEmbedWorker, MnemopiEmbedClient } from "@oh-my-soup/pi-coding-agent/mnemopi/embed-client";

const MODEL = "fast-bge-small-en-v1.5";

describe("issue #9908 — one embedding worker per model and cache, freed once idle", () => {
	it("shares concurrent and sequential requests and replaces an idle worker", async () => {
		const exits: Promise<void>[] = [];
		const client = new MnemopiEmbedClient(
			() => {
				const worker = createSlangEmbedWorker();
				const exit = Promise.withResolvers<void>();
				exits.push(exit.promise);
				return {
					...worker,
					async terminate() {
						await worker.terminate();
						exit.resolve();
					},
				};
			},
			15_000,
			100,
		);
		try {
			await Promise.all([client.ping(MODEL, "cache"), client.ping(MODEL, path.resolve("cache"))]);
			await client.ping(MODEL, "cache");
			expect(exits).toHaveLength(1);

			await exits[0];
			await client.ping(MODEL, "cache");
			expect(exits).toHaveLength(2);

			await Promise.all([client.ping(MODEL, "other-cache"), client.ping("fast-bge-base-en-v1.5", "cache")]);
			expect(exits).toHaveLength(4);
		} finally {
			await client.terminate();
			await Promise.all(exits);
		}
	}, 30_000);
});
