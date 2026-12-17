import { afterEach, beforeEach, describe, expect, it, vi } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { Settings, settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import * as asrClient from "@oh-my-soup/pi-coding-agent/stt/asr-client";
import * as downloader from "@oh-my-soup/pi-coding-agent/stt/downloader";
import { STTController, type STTControllerDependencies } from "@oh-my-soup/pi-coding-agent/stt/stt-controller";
import { getTinyModelsCacheDir, removeWithRetries, setAgentDir } from "@oh-my-soup/pi-utils";
import { beginSettingsTest, restoreSettingsTestState, type SettingsTestState } from "./helpers/settings-test-state";

const WHISPER_BASE_REPO = "openai/whisper-base";
const WHISPER_FILES = [
	"config.json",
	"generation_config.json",
	"tokenizer.json",
	"tokenizer_config.json",
	"model.safetensors",
];
const NEMOTRON_REPO = "csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25";
const ONLINE = "nemotron-streaming-en-0.6b";
const DICTATION_MODELS = (["whisper-base", "whisper-large-v3-turbo", ONLINE] as const).map(id =>
	getBundledModel("local", id),
);
const registry: STTControllerDependencies["registry"] = {
	getError: () => undefined,
	getAvailable: () => DICTATION_MODELS,
	getAll: () => DICTATION_MODELS,
	resolver: () => () => "test-key",
};

const touch = (file: string) => Bun.write(file, "x");

describe("isSttModelCached completeness", () => {
	let state: SettingsTestState | undefined;
	let tmp = "";
	let cacheDir = "";

	beforeEach(async () => {
		state = beginSettingsTest();
		tmp = await fs.mkdtemp(path.join(os.tmpdir(), "oms-stt-cache-"));
		setAgentDir(tmp);
		cacheDir = getTinyModelsCacheDir();
	});

	afterEach(async () => {
		restoreSettingsTestState(state);
		vi.restoreAllMocks();
		await removeWithRetries(tmp);
	});

	for (const { key, repo, files } of [
		{ key: "whisper-base", repo: WHISPER_BASE_REPO, files: WHISPER_FILES },
		{
			key: "nemotron-streaming-en-0.6b",
			repo: NEMOTRON_REPO,
			files: ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"],
		},
	]) {
		it(`requires all ${key} checkpoint files and ignores interrupted downloads`, async () => {
			const repoDir = path.join(cacheDir, repo);
			for (const file of files) await touch(path.join(repoDir, file));
			expect(await downloader.isSttModelCached(key)).toBe(true);

			for (const file of files) {
				const filePath = path.join(repoDir, file);
				await fs.rename(filePath, `${filePath}.part`);
				expect(await downloader.isSttModelCached(key)).toBe(false);
				await fs.writeFile(filePath, "");
				expect(await downloader.isSttModelCached(key)).toBe(false);
				await fs.unlink(filePath);
				await fs.rename(`${filePath}.part`, filePath);
			}
		});
	}

	it("aggregates checkpoint bytes and waits for model readiness after file completion", async () => {
		const key = "whisper-base";
		for (const file of WHISPER_FILES) await touch(path.join(cacheDir, WHISPER_BASE_REPO, file));
		vi.spyOn(asrClient.sttClient, "downloadModel").mockImplementation(async (modelKey, options) => {
			const progress = options!.onProgress!;
			progress({ modelKey, status: "progress", file: "config.json", loaded: 10, total: 10 });
			progress({ modelKey, status: "done", file: "config.json" });
			progress({ modelKey, status: "progress", file: "model.safetensors", loaded: 40, total: 90 });
			progress({ modelKey, status: "progress", file: "model.safetensors", loaded: 90, total: 90 });
			progress({ modelKey, status: "done", file: "model.safetensors" });
			progress({ modelKey, status: "ready" });
			return { ok: true };
		});
		const events: downloader.SttDownloadProgress[] = [];
		await downloader.downloadSttModel(key, event => events.push(event));
		expect(events[2]).toMatchObject({ repo: WHISPER_BASE_REPO, loaded: 50, total: 100, percent: 50 });
		expect(events.slice(0, -1).every(event => event.percent < 100)).toBe(true);
		expect(events.at(-1)).toMatchObject({ status: "ready", loaded: 100, total: 100, percent: 100 });
	});

	it("rejects worker success if the Whisper checkpoint is incomplete", async () => {
		vi.spyOn(asrClient.sttClient, "downloadModel").mockResolvedValue({ ok: true });
		await expect(downloader.downloadSttModel("whisper-base")).rejects.toThrow(
			`Speech model download finished without required files (${WHISPER_BASE_REPO})`,
		);
	});
});

describe("STTController preflight", () => {
	let state: SettingsTestState | undefined;
	let controller: STTController | undefined;

	function setup(reg = registry) {
		const stop = vi.fn();
		let onAudio: ((error: Error | null, samples: Float32Array) => void) | undefined;
		const capture = vi.fn(async (callback: NonNullable<typeof onAudio>) => {
			onAudio = callback;
			return { stop };
		});
		controller = new STTController(capture, { settings, registry: reg });
		const editor = {
			insertText: vi.fn(),
			setVolatileText: vi.fn(),
			clearVolatileText: vi.fn(),
			commitVolatileText: vi.fn(),
			getText: vi.fn().mockReturnValue(""),
			setText: vi.fn(),
			submit: vi.fn(),
			deleteBeforeCursor: vi.fn(),
		};
		const notifications = { showWarning: vi.fn(), showStatus: vi.fn(), clearStatus: vi.fn(), onStateChange: vi.fn() };
		const target = controller;
		return {
			target,
			capture,
			stop,
			editor,
			notifications,
			start: () => target.start(editor, notifications),
			toggle: () => target.toggle(editor, notifications),
			audioError: (error: Error) => onAudio?.(error, new Float32Array()),
		};
	}

	function warmup() {
		const called = Promise.withResolvers<void>();
		const ready = Promise.withResolvers<void>();
		const download = vi.spyOn(downloader, "downloadSttModel").mockImplementation(() => {
			called.resolve();
			return ready.promise;
		});
		return { called: called.promise, ready: ready.resolve, download };
	}

	beforeEach(async () => {
		state = beginSettingsTest();
		await Settings.init({ inMemory: true });
		settings.setModelRole("dictation", "local/whisper-base");
		vi.spyOn(asrClient.sttClient, "startStream").mockReturnValue({
			pushAudio: vi.fn(),
			stop: vi.fn().mockResolvedValue(""),
			cancel: vi.fn(),
		});
	});

	afterEach(() => {
		controller?.dispose();
		controller = undefined;
		restoreSettingsTestState(state);
		vi.restoreAllMocks();
	});

	it("starts cached offline recording even while its background warmup is unresolved", async () => {
		vi.spyOn(downloader, "isSttModelCached").mockResolvedValue(true);
		const { download } = warmup();
		const { target, toggle, notifications } = setup();
		await toggle();
		expect(target.state).toBe("recording");
		expect(asrClient.sttClient.startStream).toHaveBeenCalledWith("whisper-base", expect.anything());
		expect(download).toHaveBeenCalledTimes(1);
		expect(notifications.showStatus).not.toHaveBeenCalled();
	});

	it.each([
		{ model: ONLINE, cached: true, dispose: false },
		{ model: ONLINE, cached: true, dispose: true },
		{ model: "whisper-base", cached: false, dispose: false },
	])("waits before recording $model (cached=$cached, disposed=$dispose)", async ({ model, cached, dispose }) => {
		settings.setModelRole("dictation", `local/${model}`);
		vi.spyOn(downloader, "isSttModelCached").mockResolvedValue(cached);
		const { called, ready } = warmup();
		const { target, toggle, capture } = setup();
		const toggling = toggle();
		await called;
		expect(target.state).toBe("idle");
		expect(capture).not.toHaveBeenCalled();
		expect(asrClient.sttClient.startStream).not.toHaveBeenCalled();
		if (dispose) target.dispose();
		ready();
		await toggling;
		expect(target.state).toBe(dispose ? "idle" : "recording");
		expect(capture).toHaveBeenCalledTimes(dispose ? 0 : 1);
		if (dispose) expect(asrClient.sttClient.startStream).not.toHaveBeenCalled();
		else expect(asrClient.sttClient.startStream).toHaveBeenCalledWith(model, expect.anything());
	});

	it("cancels a pending load without a warning, then preflights again", async () => {
		settings.setModelRole("dictation", `local/${ONLINE}`);
		const called = Promise.withResolvers<void>();
		const download = vi.spyOn(downloader, "downloadSttModel").mockImplementation((_key, _progress, options) => {
			called.resolve();
			const { promise, reject } = Promise.withResolvers<void>();
			options?.signal?.addEventListener("abort", () => reject(new Error("Failed to download speech model")));
			return promise;
		});
		const { target, start, capture, notifications } = setup();
		const starting = start();
		await called.promise;
		await target.stop();
		await starting;
		expect(target.state).toBe("idle");
		expect(capture).not.toHaveBeenCalled();
		expect(asrClient.sttClient.startStream).not.toHaveBeenCalled();
		expect(notifications.showWarning).not.toHaveBeenCalled();
		download.mockResolvedValue();
		await start();
		expect(download).toHaveBeenCalledTimes(2);
		expect(target.state).toBe("recording");
	});

	it("re-runs preflight only when the role model changes", async () => {
		const cached = vi.spyOn(downloader, "isSttModelCached").mockResolvedValue(true);
		warmup();
		const { target, toggle } = setup();
		await toggle();
		expect(target.state).toBe("recording");
		settings.setModelRole("dictation", "local/whisper-large-v3-turbo");
		for (let i = 0; i < 2; i++) {
			await toggle();
			expect(target.state).toBe("idle");
			await toggle();
			expect(target.state).toBe("recording");
		}
		expect(cached.mock.calls.map(([model]) => model)).toEqual(["whisper-base", "whisper-large-v3-turbo"]);
		expect(asrClient.sttClient.startStream).toHaveBeenLastCalledWith("whisper-large-v3-turbo", expect.anything());
	});

	it("falls back to the built-in default when the dictation chain is empty", async () => {
		settings.setModelRole("dictation", "missing/model");
		vi.spyOn(downloader, "isSttModelCached").mockResolvedValue(true);
		warmup();
		const { toggle, notifications } = setup({ ...registry, getAvailable: () => [], getAll: () => [] });
		await toggle();
		expect(asrClient.sttClient.startStream).toHaveBeenCalledWith("parakeet-tdt-0.6b-v3", expect.anything());
		expect(notifications.showWarning).toHaveBeenCalledWith(
			"Dictation model missing/model not found; using the built-in local model",
		);
	});

	it("stops recording and surfaces asynchronous microphone failures", async () => {
		vi.spyOn(downloader, "isSttModelCached").mockResolvedValue(true);
		warmup();
		const { target, toggle, audioError, stop, editor, notifications } = setup();
		await toggle();
		audioError(new Error("Microphone permission denied"));
		expect(target.state).toBe("idle");
		expect(stop).toHaveBeenCalledTimes(1);
		expect(editor.clearVolatileText).toHaveBeenCalledTimes(1);
		expect(notifications.showWarning).toHaveBeenCalledWith("Microphone permission denied");
	});
});
