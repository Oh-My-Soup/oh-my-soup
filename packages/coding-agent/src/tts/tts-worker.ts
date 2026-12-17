import { PhononTts } from "@oh-my-soup/pi-natives";
import { runFramedStdioWorker } from "../daemon/modules/speech-frames";
import { errorText, replayCachedReady, sendLog } from "../subprocess/worker-runtime";
import { resolveTinyModelDevicePreference } from "../tiny/device";
import { resolveTinyModelDtypeOverride } from "../tiny/dtype";
import { ensureTtsCheckpoint } from "./checkpoint";
import { openKokoro } from "./kokoro";
import {
	getTtsLocalModelSpec,
	type KokoroTtsModelSpec,
	type PhononTtsModelSpec,
	resolveTtsSpeed,
	resolveTtsVoice,
	type TtsLocalModelKey,
	type TtsLocalModelSpec,
	ttsDurationDelta,
} from "./models";
import type { TtsTransport, TtsWorkerInbound, TtsWorkerOutbound } from "./tts-protocol";

const TTS_TASK = "text-to-speech";
const ttsDevicePreference = resolveTinyModelDevicePreference();
const ttsDtypeOverride = resolveTinyModelDtypeOverride();

/**
 * Text budget of one Phonon streaming synthesis call after the first. Segments
 * already queued are joined up to it so the model paces the sentences itself:
 * spoken one by one, short sentences come out slower and each trails ~0.6 s of
 * silence. ~400 chars is ~1 s of compute, short enough that playback of the
 * previous chunk never drains.
 */
const BATCH_CHARS = 400;
/** A segment that already ends its sentence (optionally inside closing quotes/brackets). */
const SENTENCE_END_RE = /[.!?…]["'”’)\]]*$/;

/** Per-request options: a voice the model ships and the resolved speaking rate. */
interface SpeechRequest {
	voice: string;
	speed: number;
}

/** A loaded local TTS model, whichever engine runs it. */
interface LoadedTts {
	/** Whether streaming sessions join queued segments ({@link takeBatch}). */
	readonly batches: boolean;
	synthesize(text: string, request: SpeechRequest): Promise<{ pcm: Float32Array; sampleRate: number }>;
}

const models = new Map<TtsLocalModelKey, Promise<LoadedTts>>();
let synthesizeQueue = Promise.resolve();

/**
 * In-flight streaming sessions keyed by request id. A session is created on
 * `stream-start` and torn down when its run loop finishes. Each `stream-push`
 * carries one complete speakable segment (the parent's `SpeakableStream` does
 * all splitting and normalization); segments queue here and the run loop
 * synthesizes them in arrival order, waking via `wake` when idle.
 */
interface StreamSession {
	modelKey: TtsLocalModelKey;
	voice: string | undefined;
	speed: number | undefined;
	/** Speakable segments awaiting synthesis, in arrival order. */
	queue: string[];
	/** Resolves the run loop's idle wait when a push/end/cancel arrives. */
	wake: (() => void) | null;
	ended: boolean;
	cancelled: boolean;
}
const streamSessions = new Map<string, StreamSession>();

function requireSpec(modelKey: TtsLocalModelKey): TtsLocalModelSpec {
	const spec = getTtsLocalModelSpec(modelKey);
	if (!spec) throw new Error(`Unknown local TTS model: ${modelKey}`);
	return spec;
}

function speechRequest(
	modelKey: TtsLocalModelKey,
	voice: string | undefined,
	speed: number | undefined,
): SpeechRequest {
	requireSpec(modelKey);
	return { voice: resolveTtsVoice(modelKey, voice), speed: resolveTtsSpeed(speed) };
}

/** Kokoro on the OMS kernels: the native Vulkan/CPU engine with the configured dtype. */
async function loadKokoro(
	spec: KokoroTtsModelSpec,
	modelKey: TtsLocalModelKey,
	transport: TtsTransport,
	requestId: string,
): Promise<LoadedTts> {
	// MLX is a text-only backend. Speech uses the native Vulkan/CPU engine.
	const device = ttsDevicePreference.device === "mlx" ? "auto" : ttsDevicePreference.device;
	const dtype = ttsDtypeOverride ?? spec.dtype;
	const model = await openKokoro(spec.repo, device, dtype, event =>
		transport.send({ type: "progress", id: requestId, event: { ...event, modelKey } }),
	);
	sendLog(transport, "debug", "tts: kokoro engine opened", {
		modelKey,
		repo: spec.repo,
		device: model.device,
		requestedDevice: ttsDevicePreference.device,
		dtype,
	});
	return {
		batches: false,
		async synthesize(text, { voice, speed }) {
			const output = await model.generate(text, { voice, speed });
			return { pcm: output.audio, sampleRate: output.sampling_rate };
		},
	};
}

/** Phonon through the native binding: install the pinned checkpoint (streaming per-file byte progress), then load it. */
async function loadPhonon(
	spec: PhononTtsModelSpec,
	modelKey: TtsLocalModelKey,
	transport: TtsTransport,
	requestId: string,
): Promise<LoadedTts> {
	const dir = await ensureTtsCheckpoint(spec, ({ target, loaded, size }) =>
		transport.send({
			type: "progress",
			id: requestId,
			event: {
				modelKey,
				status: loaded === 0 ? "download" : "progress",
				file: target,
				loaded,
				total: size,
				progress: (loaded / size) * 100,
			},
		}),
	);
	const model = await PhononTts.load(dir);
	sendLog(transport, "debug", "tts: phonon engine opened", { modelKey, voices: model.voices.length });
	return {
		batches: true,
		async synthesize(text, { voice, speed }) {
			const pcm = await model.synthesize(text, { voice, durationDelta: ttsDurationDelta(spec, speed) });
			return { pcm, sampleRate: model.sampleRate };
		},
	};
}

/** Load (first use downloads) the model through its engine; memoized per model. */
function loadModel(modelKey: TtsLocalModelKey, transport: TtsTransport, requestId: string): Promise<LoadedTts> {
	const spec = requireSpec(modelKey);
	const cached = replayCachedReady(models, modelKey, transport, requestId, TTS_TASK, spec.label);
	if (cached) return cached;

	const startedAt = performance.now();
	const opening =
		spec.engine === "kokoro"
			? loadKokoro(spec, modelKey, transport, requestId)
			: loadPhonon(spec, modelKey, transport, requestId);
	const loaded = opening.then(
		model => {
			sendLog(transport, "debug", "tts: local model loaded", {
				modelKey,
				engine: spec.engine,
				elapsedMs: Math.round(performance.now() - startedAt),
			});
			transport.send({
				type: "progress",
				id: requestId,
				event: { modelKey, status: "ready", task: TTS_TASK, model: spec.label },
			});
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

function enqueueRequest(
	transport: TtsTransport,
	request: Extract<TtsWorkerInbound, { type: "synthesize" | "download" }>,
): void {
	synthesizeQueue = synthesizeQueue.then(
		async () => {
			await handleQueuedRequest(transport, request);
		},
		async () => {
			await handleQueuedRequest(transport, request);
		},
	);
}

async function handleQueuedRequest(
	transport: TtsTransport,
	request: Extract<TtsWorkerInbound, { type: "synthesize" | "download" }>,
): Promise<void> {
	try {
		if (request.type === "download") {
			await loadModel(request.modelKey, transport, request.id);
			transport.send({ type: "downloaded", id: request.id });
			return;
		}
		const options = speechRequest(request.modelKey, request.voice, request.speed);
		const model = await loadModel(request.modelKey, transport, request.id);
		const { pcm, sampleRate } = await model.synthesize(request.text, options);
		transport.send({ type: "audio", id: request.id, pcm, sampleRate });
	} catch (error) {
		transport.send({ type: "error", id: request.id, error: errorText(error) });
	}
}

/**
 * Take the next synthesis input off `queue`: the first segment of a session
 * alone (fastest first audio), later ones joined with every queued segment that
 * fits {@link BATCH_CHARS}. A joined segment without sentence-final punctuation
 * (a list item or heading cut at a newline) gets a full stop, so the boundary
 * is still spoken as one.
 */
function takeBatch(queue: string[], first: string, spoke: boolean): string {
	let batch = first;
	while (spoke && queue.length > 0 && batch.length + queue[0]!.length < BATCH_CHARS) {
		batch = `${SENTENCE_END_RE.test(batch) ? batch : `${batch}.`} ${queue.shift()}`;
	}
	return batch;
}

/**
 * Drive one streaming session to completion: load the model, then synthesize
 * queued segments in arrival order (batched by {@link takeBatch} where the
 * engine paces sentences itself) — one `audio-chunk` per synthesis call,
 * followed by a single `stream-done`. Serialized through
 * {@link synthesizeQueue} so it never interleaves model access with a batch
 * synthesize/download.
 */
async function runStreamSession(transport: TtsTransport, id: string, session: StreamSession): Promise<void> {
	try {
		if (session.cancelled) return;
		const options = speechRequest(session.modelKey, session.voice, session.speed);
		const model = await loadModel(session.modelKey, transport, id);
		if (session.cancelled) return;
		let index = 0;
		while (!session.cancelled) {
			const segment = session.queue.shift();
			if (segment === undefined) {
				if (session.ended) break;
				const { promise, resolve } = Promise.withResolvers<void>();
				session.wake = resolve;
				// Re-check after arming: a push/end/cancel racing the empty shift.
				if (session.queue.length > 0 || session.ended || session.cancelled) {
					session.wake = null;
					resolve();
				}
				await promise;
				continue;
			}
			const text = model.batches ? takeBatch(session.queue, segment, index > 0) : segment;
			const { pcm, sampleRate } = await model.synthesize(text, options);
			if (session.cancelled) break;
			if (pcm.length === 0) continue;
			// Drain each chunk before the next segment so playback starts on the
			// first segment instead of after a burst at the end of the session.
			await transport.sendAndFlush({
				type: "audio-chunk",
				id,
				index: index++,
				text,
				pcm,
				sampleRate,
			});
		}
		if (!session.cancelled) transport.send({ type: "stream-done", id });
	} catch (error) {
		if (!session.cancelled) transport.send({ type: "error", id, error: errorText(error) });
	} finally {
		streamSessions.delete(id);
	}
}

function startStreamSession(
	transport: TtsTransport,
	message: Extract<TtsWorkerInbound, { type: "stream-start" }>,
): void {
	const session: StreamSession = {
		modelKey: message.modelKey,
		voice: message.voice,
		speed: message.speed,
		queue: [],
		wake: null,
		ended: false,
		cancelled: false,
	};
	streamSessions.set(message.id, session);
	synthesizeQueue = synthesizeQueue.then(
		() => runStreamSession(transport, message.id, session),
		() => runStreamSession(transport, message.id, session),
	);
}

/** Wake the session's run loop if it is parked on an empty queue. */
function wakeStreamSession(session: StreamSession): void {
	const wake = session.wake;
	session.wake = null;
	wake?.();
}

function pushToStreamSession(id: string, text: string): void {
	const session = streamSessions.get(id);
	if (!session || session.cancelled) return;
	session.queue.push(text);
	wakeStreamSession(session);
}

function endStreamSession(id: string): void {
	const session = streamSessions.get(id);
	if (!session || session.cancelled) return;
	session.ended = true;
	wakeStreamSession(session);
}

function cancelStreamSession(id: string): void {
	const session = streamSessions.get(id);
	if (!session) return;
	session.cancelled = true;
	session.queue.length = 0;
	wakeStreamSession(session);
	streamSessions.delete(id);
}

export function startTtsWorker(transport: TtsTransport): void {
	transport.onMessage(message => {
		switch (message.type) {
			case "ping":
				transport.send({ type: "pong", id: message.id });
				return;
			case "stream-start":
				startStreamSession(transport, message);
				return;
			case "stream-push":
				pushToStreamSession(message.id, message.text);
				return;
			case "stream-end":
				endStreamSession(message.id);
				return;
			case "stream-cancel":
				cancelStreamSession(message.id);
				return;
			default:
				enqueueRequest(transport, message);
				return;
		}
	});
}

/** Process entry of `__oms_worker_tts`: serve the daemon `speech` module over stdio frames. */
export function runTtsWorker(): Promise<void> {
	return runFramedStdioWorker<TtsWorkerInbound, TtsWorkerOutbound>(startTtsWorker);
}
