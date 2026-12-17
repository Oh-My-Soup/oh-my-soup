/** Isolate the local CPU encoder's blocking inference from the agent event loop. */
import {
	cpuLocalModelInitializer,
	type LocalEmbeddingModel,
	type StandardEmbeddingModel,
} from "@oh-my-soup/pi-mnemopi/core/embeddings";
import type { MnemopiEmbedModelId, MnemopiEmbedTransport, MnemopiEmbedWorkerInbound } from "./embed-protocol";

let loaded: Promise<LocalEmbeddingModel> | null = null;
let loadedKey = "";

function ensureLoaded(model: MnemopiEmbedModelId, cacheDir: string | undefined): Promise<LocalEmbeddingModel> {
	const key = `${model}\u0000${cacheDir ?? ""}`;
	if (loaded !== null && loadedKey === key) return loaded;
	const loading = cpuLocalModelInitializer({
		model: model as StandardEmbeddingModel,
		cacheDir,
		// The parent tracks first-use downloads; the subprocess has no terminal to draw on.
		showDownloadProgress: false,
	}).catch(error => {
		// A failed load must not poison this key or evict a newer load.
		if (loaded === loading) {
			loaded = null;
			loadedKey = "";
		}
		throw error;
	});
	loaded = loading;
	loadedKey = key;
	return loading;
}

async function handleRequest(
	transport: MnemopiEmbedTransport,
	message: Exclude<MnemopiEmbedWorkerInbound, { type: "ping" }>,
): Promise<void> {
	try {
		// An embed may be the first request after idle eviction.
		const instance = await ensureLoaded(message.model, message.cacheDir);
		if (message.type === "init") {
			transport.send({ type: "ready", id: message.id });
			return;
		}
		const vectors: number[][] = [];
		for await (const batch of instance.embed(message.texts, message.batchSize)) {
			for (const row of batch) vectors.push(row);
		}
		transport.send({ type: "vectors", id: message.id, vectors });
	} catch (error) {
		transport.send({
			type: "error",
			id: message.id,
			error: error instanceof Error ? error.message : String(error),
		});
	}
}

export function startMnemopiEmbedWorker(transport: MnemopiEmbedTransport): void {
	transport.onMessage(message => {
		if (message.type === "ping") transport.send({ type: "pong", id: message.id });
		else void handleRequest(transport, message);
	});
}
