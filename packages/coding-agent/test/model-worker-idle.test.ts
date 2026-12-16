import { afterEach, beforeEach, describe, expect, it, vi } from "bun:test";
import { bindEffects } from "../src/config/registry";
import { Settings } from "../src/config/settings";
import { GPU_IDLE_MS } from "../src/gpu/protocol";
import { SttClient } from "../src/stt/asr-client";
import type { SttWorkerInbound, SttWorkerOutbound } from "../src/stt/asr-protocol";
import { DEFAULT_STT_MODEL_KEY } from "../src/stt/models";
import type { RefCountedWorkerHandle } from "../src/subprocess/worker-client";
import { cfgGpuIdleMinutes } from "../src/tools/settings";

// Drive the real client and host through their IPC boundary without loading weights.
class SpeechPipe implements RefCountedWorkerHandle<SttWorkerInbound, SttWorkerOutbound> {
	readonly sent: SttWorkerInbound[] = [];
	readonly errors = new Set<(error: Error) => void>();
	#listeners = new Set<(message: SttWorkerOutbound) => void>();
	referenced = false;
	terminations = 0;

	send(message: SttWorkerInbound): void {
		if (this.terminations) throw new Error("send to retired worker");
		this.sent.push(message);
	}

	onMessage(handler: (message: SttWorkerOutbound) => void): () => void {
		this.#listeners.add(handler);
		return () => this.#listeners.delete(handler);
	}

	onError(handler: (error: Error) => void): () => void {
		this.errors.add(handler);
		return () => this.errors.delete(handler);
	}

	reply(message: SttWorkerOutbound): void {
		for (const listener of this.#listeners) listener(message);
	}

	ref(): void {
		this.referenced = true;
	}

	unref(): void {
		this.referenced = false;
	}

	async terminate(): Promise<void> {
		this.terminations++;
	}
}

const model = DEFAULT_STT_MODEL_KEY;
const audio = Float32Array.of(0);

describe("speech worker residency", () => {
	let client: SttClient;
	let workers: SpeechPipe[];

	beforeEach(() => {
		vi.useFakeTimers();
		workers = [];
		client = new SttClient(() => {
			const pipe = new SpeechPipe();
			workers.push(pipe);
			return pipe;
		});
	});

	afterEach(async () => {
		await client.terminate();
		vi.useRealTimers();
	});

	it("updates a warm worker's deadline when the idle setting changes", async () => {
		const settings = Settings.isolated({ "gpu.idleMinutes": 1 });
		const release = bindEffects(settings);
		try {
			const request = client.transcribe(model, audio);
			const worker = workers[0]!;
			worker.reply({ type: "transcription", id: worker.sent[0]!.id, text: "ready" });
			await request;
			cfgGpuIdleMinutes.override(settings, 3);
			vi.advanceTimersByTime(60_000);
			expect(worker.terminations).toBe(0);
			cfgGpuIdleMinutes.override(settings, 1);
			vi.advanceTimersByTime(60_000);
			expect(worker.terminations).toBe(1);
		} finally {
			cfgGpuIdleMinutes.override(settings, GPU_IDLE_MS / 60_000);
			release();
		}
	});

	it("reuses the warm worker and starts a full idle window only after the last concurrent reply", async () => {
		const initial = client.transcribe(model, audio);
		const worker = workers[0]!;
		worker.reply({ type: "transcription", id: worker.sent[0]!.id, text: "initial" });
		await initial;
		vi.advanceTimersByTime(GPU_IDLE_MS - 1);

		const first = client.transcribe(model, audio);
		const second = client.transcribe(model, audio);
		expect(workers).toHaveLength(1);
		worker.reply({ type: "transcription", id: worker.sent[2]!.id, text: "second" });
		expect(await second).toBe("second");
		vi.advanceTimersByTime(GPU_IDLE_MS);
		expect(worker.terminations).toBe(0);
		expect(worker.referenced).toBe(true);
		worker.reply({ type: "transcription", id: worker.sent[1]!.id, text: "first" });
		expect(await first).toBe("first");
		expect(worker.referenced).toBe(false);

		vi.advanceTimersByTime(GPU_IDLE_MS - 1);
		expect(worker.terminations).toBe(0);
		vi.advanceTimersByTime(1);
		expect(worker.terminations).toBe(1);
		expect(workers).toHaveLength(1);

		const next = client.transcribe(model, audio);
		const fresh = workers[1]!;
		fresh.reply({ type: "transcription", id: fresh.sent[0]!.id, text: "fresh" });
		expect(await next).toBe("fresh");
	});

	it("keeps a live stream through silence and the final flush even when the pending map empties", async () => {
		const batch = client.transcribe(model, audio);
		const worker = workers[0]!;
		const live = client.startStream(model);
		const other = client.startStream(model);
		worker.reply({ type: "transcription", id: worker.sent[0]!.id, text: "batch" });
		await batch;
		other.cancel();
		vi.advanceTimersByTime(GPU_IDLE_MS);
		expect(worker.referenced).toBe(true);
		live.pushAudio(audio);
		const stopped = live.stop();
		vi.advanceTimersByTime(GPU_IDLE_MS);
		expect(worker.terminations).toBe(0);
		worker.reply({ type: "stream_done", id: worker.sent[1]!.id, text: "tail" });
		expect(await stopped).toBe("tail");
		vi.advanceTimersByTime(GPU_IDLE_MS);
		expect(worker.terminations).toBe(1);
	});

	it("isolates a replacement from a disposed worker's deadline and late errors", async () => {
		client.startStream(model).cancel();
		const old = workers[0]!;
		const [lateError] = old.errors;
		vi.advanceTimersByTime(GPU_IDLE_MS - 1);
		const disposing = client.terminate();
		client.startStream(model).cancel();
		const replacement = workers[1]!;
		await disposing;
		lateError!(new Error("late exit"));
		vi.advanceTimersByTime(1);
		expect(old.terminations).toBe(1);
		expect(replacement.terminations).toBe(0);
		vi.advanceTimersByTime(GPU_IDLE_MS - 1);
		expect(replacement.terminations).toBe(1);
	});

	it("lets a worker-error listener retry immediately without failing the retry along with the old work", async () => {
		const pending = client.transcribe(model, audio);
		let retry: Promise<string> | undefined;
		const unsubscribe = client.onProgress(event => {
			if (event.status !== "error") return;
			unsubscribe();
			retry = client.transcribe(model, audio);
		});
		const [fail] = workers[0]!.errors;
		fail!(new Error("worker crashed"));
		await expect(pending).rejects.toThrow("worker crashed");
		const replacement = workers[1]!;
		vi.advanceTimersByTime(GPU_IDLE_MS);
		expect(replacement.terminations).toBe(0);
		replacement.reply({ type: "transcription", id: replacement.sent[0]!.id, text: "recovered" });
		expect(await retry).toBe("recovered");
	});
});
