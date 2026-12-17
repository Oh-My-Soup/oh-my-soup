import { slangLibraryPath } from "@oh-my-soup/pi-mnemopi/core/slang-path";
import { errorMessage } from "@oh-my-soup/pi-utils";
import { runFramedStdioWorker } from "../daemon/modules/speech-frames";
import { modelFile, type ModelProgress } from "../inference/checkpoint";
import { errorText, replayCachedReady, sendLog } from "../subprocess/worker-runtime";
import { resolveTinyModelDevicePreference, type TinyNativeDevice } from "../tiny/device";
import { resolveTinyModelDtypeOverride } from "../tiny/dtype";
import type { SttTransport, SttWorkerInbound, SttWorkerOutbound } from "./asr-protocol";
import { type EndpointerEvent, StreamEndpointer } from "./endpointer";
import { getSttModelSpec, type SttModel, type SttModelKey } from "./models";
import type { OnlineRecognizer, OnlineStream } from "./recognizer-types";
import { openSpeechRecognizer, type SpeechRecognizer } from "./vulkan/recognizer";
import { openWhisper, type WhisperRecognizer } from "./whisper";

const ASR_TASK = "automatic-speech-recognition";
// The client resamples to 16 kHz mono float32 for both local recognizers.
const ASR_SAMPLE_RATE = 16_000;
const ONLINE_TERMINAL_PADDING = new Float32Array(ASR_SAMPLE_RATE * 0.6);

/** A warm model plus the engine that loaded it; cached per tier key. */
type LoadedModel = { engine: "whisper"; recognizer: WhisperRecognizer } | ({ engine: "transducer" } & SpeechRecognizer);

const models = new Map<SttModelKey, Promise<LoadedModel>>();
// Serialize all model inference on a single chain: the recognizers are not
// guaranteed reentrant and transducer streams share device scratch. Batch
// transcribes and live-stream segment/partial decodes share this lock.
let modelLock = Promise.resolve();
function runOnModel<T>(work: () => Promise<T>): Promise<T> {
	const run = modelLock.then(work, work);
	modelLock = run.then(
		() => undefined,
		() => undefined,
	);
	return run;
}

function localModelDevice(): TinyNativeDevice {
	const requested = process.env.PI_STT_DEVICE?.trim().toLowerCase();
	if (requested === "cpu" || requested === "vulkan") return requested;
	if (requested && requested !== "auto") {
		throw new Error(`Unsupported PI_STT_DEVICE=${requested}. Use auto, cpu or vulkan.`);
	}
	const { device } = resolveTinyModelDevicePreference();
	if (device === "cpu") return "cpu";
	if (!requested && device === "vulkan") return "vulkan";
	return process.platform === "win32" || process.platform === "linux" ? "auto" : "cpu";
}

async function openTransducer(
	spec: Extract<SttModel, { engine: "transducer" }>,
	device: TinyNativeDevice,
	progress: ModelProgress,
	transport: SttTransport,
	requestId: string,
): Promise<SpeechRecognizer> {
	const { repo, files } = spec;
	const paths = {
		encoder: await modelFile(repo, files.encoder, progress),
		decoder: await modelFile(repo, files.decoder, progress),
		joiner: await modelFile(repo, files.joiner, progress),
		tokens: await modelFile(repo, files.tokens, progress),
	};
	const online = spec.mode === "online";
	if (device !== "cpu") {
		try {
			if (slangLibraryPath()) return await openSpeechRecognizer(paths, online, "vulkan");
			if (device === "vulkan") throw new Error("Slang compiler not found. Set SLANG_DIR or put slangc on PATH.");
		} catch (error) {
			if (device === "vulkan") {
				throw new Error(`Vulkan initialization failed for ${spec.key}: ${errorMessage(error)}`, { cause: error });
			}
			sendLog(transport, "warn", "stt: Vulkan initialization failed; falling back to CPU", {
				modelKey: spec.key,
				repo,
				error: errorMessage(error),
			});
			transport.send({
				type: "device_fallback",
				id: requestId,
				modelKey: spec.key,
				device: "vulkan",
				fallbackDevice: "cpu",
				error: errorMessage(error),
			});
		}
	}
	return openSpeechRecognizer(paths, online, "cpu");
}

async function openModel(
	spec: SttModel,
	transport: SttTransport,
	requestId: string,
	progress: ModelProgress,
): Promise<LoadedModel> {
	const { key: modelKey, repo, engine } = spec;
	const device = localModelDevice();
	const startedAt = performance.now();
	if (engine === "whisper") {
		const dtype = resolveTinyModelDtypeOverride() ?? spec.dtype;
		const recognizer = await openWhisper(repo, device, dtype, progress);
		sendLog(transport, "debug", "stt: local model loaded", {
			modelKey,
			repo,
			engine,
			device: recognizer.device,
			requestedDevice: device,
			dtype,
			elapsedMs: Math.round(performance.now() - startedAt),
		});
		return { engine, recognizer };
	}
	const model = await openTransducer(spec, device, progress, transport, requestId);
	sendLog(transport, "debug", "stt: local model loaded", {
		modelKey,
		repo,
		engine,
		device: model.device,
		requestedDevice: device,
		elapsedMs: Math.round(performance.now() - startedAt),
	});
	return { engine, ...model };
}

async function loadModel(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<LoadedModel> {
	const spec = getSttModelSpec(modelKey);
	if (!spec) throw new Error(`Unknown stt model: ${modelKey}`);
	const cached = replayCachedReady(models, modelKey, transport, requestId, ASR_TASK, spec.repo);
	if (cached) return cached;

	const progress: ModelProgress = event =>
		transport.send({ type: "progress", id: requestId, event: { ...event, modelKey } });
	const loaded = openModel(spec, transport, requestId, progress).then(
		model => {
			progress({ status: "ready", task: ASR_TASK, model: spec.repo });
			return model;
		},
		error => {
			models.delete(modelKey);
			throw error;
		},
	);
	models.set(modelKey, loaded);
	return loaded;
}

async function decodeSegment(
	model: LoadedModel,
	spec: SttModel,
	audio: Float32Array,
	language: string | undefined,
): Promise<string> {
	if (model.engine === "whisper") {
		return (await model.recognizer.transcribe(audio, spec.englishOnly ? undefined : language)).trim();
	}
	if (model.mode === "online") {
		const stream = model.recognizer.createStream();
		acceptOnlineAudio(model.recognizer, stream, audio);
		return finishOnlineStream(model.recognizer, stream);
	}
	const stream = model.recognizer.createStream();
	stream.acceptWaveform({ samples: audio, sampleRate: ASR_SAMPLE_RATE });
	const result = await model.recognizer.decodeAsync(stream);
	return result.text.trim();
}

async function transcribeAudio(
	transport: SttTransport,
	requestId: string,
	modelKey: SttModelKey,
	audio: Float32Array,
	language: string | undefined,
): Promise<string> {
	const spec = getSttModelSpec(modelKey);
	if (!spec) throw new Error(`Unknown stt model: ${modelKey}`);
	const model = await loadModel(modelKey, transport, requestId);
	return runOnModel(() => decodeSegment(model, spec, audio, language));
}

async function handleBatchRequest(
	transport: SttTransport,
	request: Extract<SttWorkerInbound, { type: "transcribe" | "download" }>,
): Promise<void> {
	try {
		if (request.type === "download") {
			await loadModel(request.modelKey, transport, request.id);
			transport.send({ type: "downloaded", id: request.id });
			return;
		}
		const text = await transcribeAudio(transport, request.id, request.modelKey, request.audio, request.language);
		transport.send({ type: "transcription", id: request.id, text });
	} catch (error) {
		transport.send({ type: "error", id: request.id, error: errorText(error) });
	}
}

// ── Live streaming sessions ─────────────────────────────────────────

/** State for one in-flight native-online or endpointer-driven streaming session. */
interface StreamingSession {
	id: string;
	spec: SttModel;
	language: string | undefined;
	model: Promise<LoadedModel>;
	endpointer: StreamEndpointer;
	/** Online models consume each incoming chunk once, retaining one native stream. */
	audioQueue: Float32Array[];
	onlineStream?: OnlineStream;
	lastPartial: string;
	/** Finalized segments awaiting decode, in order. */
	segmentQueue: Float32Array[];
	/** Latest in-progress segment audio awaiting a volatile partial decode (coalesced). */
	pendingPartial: Float32Array | null;
	/** Committed segment transcripts, joined for the final result. */
	committed: string[];
	segmentIndex: number;
	pumping: boolean;
	cancelled: boolean;
	ended: boolean;
}

const sessions = new Map<string, StreamingSession>();

function startStreamingSession(
	transport: SttTransport,
	request: Extract<SttWorkerInbound, { type: "stream_start" }>,
): void {
	const spec = getSttModelSpec(request.modelKey);
	if (!spec) {
		transport.send({ type: "error", id: request.id, error: `Unknown stt model: ${request.modelKey}` });
		return;
	}
	const session: StreamingSession = {
		id: request.id,
		spec,
		language: request.language,
		// Defer loading until the session is registered; filter download callbacks too.
		model: Promise.resolve().then(() =>
			loadModel(
				request.modelKey,
				{
					...transport,
					send: message => {
						if (!session.cancelled) transport.send(message);
					},
				},
				request.id,
			),
		),
		endpointer: new StreamEndpointer(),
		audioQueue: [],
		lastPartial: "",
		segmentQueue: [],
		pendingPartial: null,
		committed: [],
		segmentIndex: 0,
		pumping: false,
		cancelled: false,
		ended: false,
	};
	sessions.set(request.id, session);
	// Observe load failures even if no audio arrives (or startup is cancelled).
	void pumpSession(session, transport);
}

function ingestStreamEvents(session: StreamingSession, events: EndpointerEvent[]): void {
	for (const event of events) {
		if (event.kind === "segment") session.segmentQueue.push(event.audio);
		else session.pendingPartial = event.audio;
	}
}

function commitOnlineSegment(session: StreamingSession, transport: SttTransport, text: string): void {
	if (text.length > 0) {
		session.committed.push(text);
		transport.send({ type: "segment", id: session.id, index: session.segmentIndex++, text });
	}
	session.lastPartial = "";
}

function acceptOnlineAudio(
	recognizer: OnlineRecognizer,
	stream: OnlineStream,
	audio: Float32Array,
	onDecode?: () => void,
): void {
	// A batch request can contain an entire recording. Drain as we go so the
	// online feature extractor only buffers one second plus its overlap.
	for (let offset = 0; offset < audio.length; offset += ASR_SAMPLE_RATE) {
		const samples = audio.length <= ASR_SAMPLE_RATE ? audio : audio.subarray(offset, offset + ASR_SAMPLE_RATE);
		stream.acceptWaveform({ samples, sampleRate: ASR_SAMPLE_RATE });
		while (recognizer.isReady(stream)) {
			recognizer.decode(stream);
			onDecode?.();
		}
	}
}

function finishOnlineStream(recognizer: OnlineRecognizer, stream: OnlineStream): string {
	stream.acceptWaveform({ samples: ONLINE_TERMINAL_PADDING, sampleRate: ASR_SAMPLE_RATE });
	stream.inputFinished();
	while (recognizer.isReady(stream)) recognizer.decode(stream);
	return recognizer.getResult(stream).text.trim();
}

async function pumpOnlineSession(
	session: StreamingSession,
	transport: SttTransport,
	recognizer: OnlineRecognizer,
): Promise<void> {
	await runOnModel(async () => {
		if (session.cancelled) return;
		const stream = (session.onlineStream ??= recognizer.createStream());
		const onDecode = () => {
			const text = recognizer.getResult(stream).text.trim();
			if (text !== session.lastPartial) {
				session.lastPartial = text;
				transport.send({ type: "partial", id: session.id, text });
			}
			if (recognizer.isEndpoint(stream)) {
				commitOnlineSegment(session, transport, text);
				recognizer.reset(stream);
			}
		};
		for (const audio of session.audioQueue) acceptOnlineAudio(recognizer, stream, audio, onDecode);
		session.audioQueue.length = 0;
		if (!session.ended) return;
		commitOnlineSegment(session, transport, finishOnlineStream(recognizer, stream));
		transport.send({ type: "stream_done", id: session.id, text: session.committed.join(" ") });
		sessions.delete(session.id);
	});
}

/**
 * Drain a session's pending work: finalized segments first (committed in order),
 * then a single coalesced partial preview. Re-entrant-safe via `pumping`; new
 * audio that arrives mid-decode is picked up when the current decode resolves.
 */
async function pumpSession(session: StreamingSession, transport: SttTransport): Promise<void> {
	if (session.pumping) return;
	session.pumping = true;
	try {
		const model = await session.model;
		if (model.engine === "transducer" && model.mode === "online") {
			// Audio or Stop can arrive while awaiting the model lock; drain again
			// until neither queued audio nor an unfinished Stop remains.
			while (!session.cancelled && sessions.get(session.id) === session) {
				await pumpOnlineSession(session, transport, model.recognizer);
				if (session.audioQueue.length === 0 && !session.ended) break;
			}
			return;
		}
		while (!session.cancelled) {
			if (session.segmentQueue.length > 0) {
				const audio = session.segmentQueue.shift()!;
				// A fresh segment supersedes any queued preview for the prior one.
				session.pendingPartial = null;
				const text = await runOnModel(() => decodeSegment(model, session.spec, audio, session.language));
				if (session.cancelled) return;
				if (text.length > 0) {
					session.committed.push(text);
					transport.send({ type: "segment", id: session.id, index: session.segmentIndex++, text });
				}
				continue;
			}
			if (session.pendingPartial) {
				const audio = session.pendingPartial;
				session.pendingPartial = null;
				const startedAt = performance.now();
				const text = await runOnModel(() => decodeSegment(model, session.spec, audio, session.language));
				if (session.cancelled) return;
				session.endpointer.notePartialDecode(performance.now() - startedAt);
				if (!session.endpointer.partialsEnabled) session.pendingPartial = null;
				// Skip a now-stale preview if a segment finalized mid-decode.
				if (text.length > 0 && session.segmentQueue.length === 0) {
					transport.send({ type: "partial", id: session.id, text });
				}
				continue;
			}
			break;
		}
		if (session.ended && !session.cancelled && session.segmentQueue.length === 0 && !session.pendingPartial) {
			transport.send({ type: "stream_done", id: session.id, text: session.committed.join(" ") });
			sessions.delete(session.id);
		}
	} catch (error) {
		if (!session.cancelled) transport.send({ type: "error", id: session.id, error: errorText(error) });
		sessions.delete(session.id);
	} finally {
		session.pumping = false;
	}
}

function handleStreamMessage(
	transport: SttTransport,
	message: Extract<SttWorkerInbound, { type: "stream_start" | "stream_audio" | "stream_stop" | "stream_cancel" }>,
): void {
	if (message.type === "stream_start") {
		startStreamingSession(transport, message);
		return;
	}
	const session = sessions.get(message.id);
	if (!session || session.cancelled) return;
	switch (message.type) {
		case "stream_audio":
			if (session.ended) return;
			if (session.spec.engine === "transducer" && session.spec.mode === "online") {
				session.audioQueue.push(message.audio);
			} else {
				ingestStreamEvents(session, session.endpointer.push(message.audio));
			}
			void pumpSession(session, transport);
			return;
		case "stream_stop":
			if (session.ended) return;
			session.ended = true;
			session.pendingPartial = null;
			if (!(session.spec.engine === "transducer" && session.spec.mode === "online")) {
				ingestStreamEvents(session, session.endpointer.flush());
			}
			void pumpSession(session, transport);
			return;
		case "stream_cancel":
			session.cancelled = true;
			session.audioQueue.length = 0;
			session.segmentQueue.length = 0;
			session.pendingPartial = null;
			sessions.delete(message.id);
			return;
	}
}

export function startSttWorker(transport: SttTransport): void {
	transport.onMessage(message => {
		switch (message.type) {
			case "ping":
				transport.send({ type: "pong", id: message.id });
				return;
			case "transcribe":
			case "download":
				void handleBatchRequest(transport, message);
				return;
			default:
				handleStreamMessage(transport, message);
				return;
		}
	});
}

/** Process entry of `__oms_worker_stt`: serve the daemon `speech` module over stdio frames. */
export function runSttWorker(): Promise<void> {
	return runFramedStdioWorker<SttWorkerInbound, SttWorkerOutbound>(startSttWorker);
}
