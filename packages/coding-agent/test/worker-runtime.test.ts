import { describe, expect, it } from "bun:test";
import { replayCachedReady, type WorkerProgressTransport } from "../src/subprocess/worker-runtime";

describe("worker model readiness", () => {
	it("replays readiness for warming and warm models with each caller's request id", async () => {
		const pending = Promise.withResolvers<string>();
		const cache = new Map([["tiny", pending.promise]]);
		const messages: Parameters<WorkerProgressTransport<string>["send"]>[0][] = [];
		const transport: WorkerProgressTransport<string> = { send: message => messages.push(message) };
		const replay = (key: string, id: string) => replayCachedReady(cache, key, transport, id, "generate", "repo");

		expect(replay("other", "miss")).toBeUndefined();
		expect(replay("tiny", "loading")).toBe(pending.promise);
		expect(messages).toHaveLength(0);
		pending.resolve("loaded");
		await pending.promise;
		const event = { modelKey: "tiny", status: "ready", task: "generate", model: "repo" } as const;
		expect(messages).toEqual([{ type: "progress", id: "loading", event }]);
		await replay("tiny", "warm");
		expect(messages).toEqual([
			{ type: "progress", id: "loading", event },
			{ type: "progress", id: "warm", event },
		]);
	});

	it("does not announce readiness when the cached model fails to load", async () => {
		const failure = new Error("Invalid checkpoint");
		const cache = new Map([["tiny", Promise.reject(failure)]]);
		let sent = false;
		const transport = {
			send() {
				sent = true;
			},
		};
		const replay = replayCachedReady(cache, "tiny", transport, "loading", "generate", "repo");
		expect(await replay?.catch(error => error)).toBe(failure);
		expect(sent).toBe(false);
	});
});
