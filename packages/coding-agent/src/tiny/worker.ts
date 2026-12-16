/**
 * Native tiny-model worker. One process per local model serves every oms
 * client on the machine until idle. TinyWorkerServer serializes requests,
 * so a single resident decoder can reuse its cache across generations.
 */
import { logger, setProcessName } from "@oh-my-soup/pi-utils";
import { loadCheckpoint, modelFile, type ModelProgress } from "../inference/checkpoint";
import { LinearEngine } from "../inference/linear";
import { type ChatTokenizer, openChatTokenizer } from "./completion-prompt";
import { openDecoder, type TinyDecoder } from "./decoder";
import { MLX_DEVICE, resolveTinyModelDevicePreference } from "./device";
import { resolveTinyModelDtypeOverride } from "./dtype";
import { getTinyLocalModelSpec, isTinyLocalModelKey, type TinyTitleLocalModelSpec } from "./models";
import {
	TINY_WORKER_IDLE_MS,
	TINY_WORKER_IDLE_MS_ENV,
	TINY_WORKER_MODEL_ENV,
	TINY_WORKER_SOCKET_ENV,
	TINY_WORKER_TAG_ENV,
	type TinyWorkerRequest,
} from "./title-protocol";
import { TinyWorkerServer } from "./worker-server";

interface GenerationConfig {
	bos_token_id: number;
	eos_token_id: number | number[];
	repetition_penalty?: number;
}

interface NativeModel {
	engine: LinearEngine;
	decoder: TinyDecoder;
	tokenizer: ChatTokenizer;
	eos: Set<number>;
	repetitionPenalty: number;
}

async function openNativeModel(spec: TinyTitleLocalModelSpec, progress: ModelProgress): Promise<NativeModel> {
	const startedAt = performance.now();
	const { device } = resolveTinyModelDevicePreference();
	const dtype = resolveTinyModelDtypeOverride() ?? spec.dtype;
	const { repo } = spec;
	const [config, generation, tokenizer]: [Record<string, unknown>, GenerationConfig, ChatTokenizer] =
		await Promise.all([
			modelFile(repo, "config.json", progress).then(file => Bun.file(file).json()),
			modelFile(repo, "generation_config.json", progress).then(file => Bun.file(file).json()),
			openChatTokenizer(repo, progress),
		]);
	// Generation configs include alternate end-of-turn IDs absent from config.json.
	const end = generation.eos_token_id;
	const eos = new Set(Array.isArray(end) ? end : [end]);
	const weights = await loadCheckpoint(repo, progress);
	// An explicit MLX request reaches this worker only if MLX was unavailable.
	const engine = new LinearEngine(device === MLX_DEVICE ? "cpu" : device, dtype);
	try {
		const decoder = openDecoder(weights, config, engine);
		engine.prepare();
		// Exercise the selected backend before acknowledging a successful load.
		decoder.reset();
		decoder.step(generation.bos_token_id);
		logger.debug("tiny-model: local model loaded", {
			modelKey: spec.key,
			repo,
			device: engine.device,
			requestedDevice: device,
			dtype,
			elapsedMs: Math.round(performance.now() - startedAt),
		});
		return { engine, decoder, tokenizer, eos, repetitionPenalty: generation.repetition_penalty ?? 1 };
	} catch (error) {
		engine.close();
		throw error;
	}
}

async function chat(model: NativeModel, request: Extract<TinyWorkerRequest, { type: "chat" }>): Promise<string> {
	const { decoder, tokenizer, eos, repetitionPenalty } = model;
	const prompt = tokenizer.encode(request.messages, request.prefill);
	if (!prompt.length) throw new Error("Tiny chat template produced an empty prompt");
	const seen = repetitionPenalty === 1 ? undefined : new Set(prompt);
	const generated: number[] = [];
	decoder.reset();
	let token = prompt[0]!;
	let nextPrompt = 1;
	let yieldAt = performance.now() + 100;
	while (generated.length < request.maxNewTokens) {
		// Long CPU prefills must not starve the shared worker's ping/shutdown channel.
		if (performance.now() >= yieldAt) {
			await Bun.sleep(0);
			yieldAt = performance.now() + 100;
		}
		if (nextPrompt < prompt.length) {
			decoder.prefill(token);
			token = prompt[nextPrompt++]!;
			continue;
		}
		const logits = decoder.step(token);
		if (seen) {
			for (const id of seen) {
				const score = logits[id]!;
				logits[id] = score < 0 ? score * repetitionPenalty : score / repetitionPenalty;
			}
		}
		token = 0;
		for (let i = 1; i < logits.length; i++) {
			if (logits[i]! > logits[token]!) token = i;
		}
		if (eos.has(token)) break;
		generated.push(token);
		seen?.add(token);
		// Never match a few-shot example or the assistant prefill. A stop
		// string may span several tokens, including byte fragments.
		if (request.stop && tokenizer.decode(generated, false).includes(request.stop)) break;
	}
	return tokenizer.decode(generated, true);
}

/** Run the native worker for the model/endpoint selected by the CLI worker host environment. */
export async function startTinyWorkerFromEnvironment(): Promise<void> {
	const endpoint = process.env[TINY_WORKER_SOCKET_ENV];
	const modelKey = process.env[TINY_WORKER_MODEL_ENV];
	const tag = process.env[TINY_WORKER_TAG_ENV];
	if (!endpoint || !modelKey || !tag) throw new Error("tiny worker environment is incomplete");
	if (!isTinyLocalModelKey(modelKey)) throw new Error(`Unknown tiny local model: ${modelKey}`);
	const spec = getTinyLocalModelSpec(modelKey);
	if (!spec) throw new Error(`Unknown tiny local model: ${modelKey}`);
	setProcessName(`oms tiny ${modelKey}`);
	let model: NativeModel | undefined;
	const server = new TinyWorkerServer({
		tag,
		idleMs: Number(process.env[TINY_WORKER_IDLE_MS_ENV]) || TINY_WORKER_IDLE_MS,
		async handle(request, reply) {
			const { id } = request;
			if (!model || request.type === "load") {
				const progress: ModelProgress = event =>
					reply.send({ type: "progress", id, event: { ...event, modelKey } });
				model ??= await openNativeModel(spec, progress);
				progress({ status: "ready", task: "text-generation", model: spec.repo });
			}
			if (request.type === "load") {
				reply.send({ type: "loaded", id });
				return;
			}
			const text = await chat(model, request);
			reply.send({ type: "text", id, text });
		},
	});
	try {
		await server.serve(endpoint);
	} finally {
		model?.engine.close();
	}
}
