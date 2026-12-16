import { parentPort, workerData } from "node:worker_threads";
import { ensureEmbeddingModel } from "@oh-my-soup/pi-mnemopi/core/fastembed-model-cache";
import { openSlangEncoder, type SlangEncoder, SlangUnavailableError } from "@oh-my-soup/pi-mnemopi/core/slang-encoder";
import { consumeWorkerInbox } from "@oh-my-soup/pi-utils/worker-host";
import type { SlangWorkerData, SlangWorkerInbound, SlangWorkerOutbound } from "./embed-protocol";
import { selectBackends } from "./slang-native";

if (!parentPort) throw new Error("slang-worker: missing parentPort");

const port = parentPort;
const { library }: SlangWorkerData = workerData;
const inbox = consumeWorkerInbox();
let encoder: SlangEncoder | undefined;
let pending = Promise.resolve();
let stopping = false;

function send(message: SlangWorkerOutbound): void {
	port.postMessage(message);
}

async function handle(request: SlangWorkerInbound): Promise<void> {
	const { id } = request;
	try {
		if (request.type === "ping") {
			send({ type: "pong", id });
			return;
		}
		if (request.type === "shutdown") {
			encoder?.close();
			send({ type: "stopped", id });
			return;
		}

		// Each thread owns one model. Publish only a fully opened encoder so the next call can retry a failed load.
		if (!encoder) {
			if (!library)
				throw new Error("Slang compiler not found. Set SLANG_DIR to the SDK root or put slangc on PATH.");
			const { modelPath, pooling } = await ensureEmbeddingModel(request.model, request.cacheDir);
			send({ type: "initializing", id });
			encoder = await openSlangEncoder(library, modelPath, pooling, selectBackends());
			send({ type: "log", level: "debug", msg: "mnemopi-embed: Slang ready", meta: { device: encoder.device } });
		}
		if (request.type === "init") send({ type: "ready", id });
		else send({ type: "vectors", id, vectors: await encoder.embed(request.texts, request.batchSize) });
	} catch (error) {
		send({
			type: "error",
			id,
			error: error instanceof Error ? error.message : String(error),
			gpuUnavailable: request.type === "embed" && error instanceof SlangUnavailableError,
		});
	} finally {
		if (request.type === "shutdown") port.close();
	}
}

function enqueue(message: unknown): void {
	if (stopping) return;
	const request = message as SlangWorkerInbound;
	// Shutdown drains earlier requests, including an in-flight model load, and is always last.
	if (request.type === "shutdown") stopping = true;
	pending = pending.then(() => handle(request));
}

if (inbox) inbox.bind(enqueue);
else port.on("message", enqueue);
