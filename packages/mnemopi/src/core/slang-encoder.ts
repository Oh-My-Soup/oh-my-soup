import shader from "./encoder.slang" with { type: "text" };
import { planEncoder, type SlangPlan, type SlangRunner } from "./slang-plan";
import { loadSlangTokenizer } from "./slang-tokenizer";
import { openVulkan } from "./slang-vulkan";
import { loadSlangWeights, type SlangWeights } from "./slang-weights";

export interface SlangBackend {
	readonly name: string;
	open(
		library: string,
		source: string,
		plan: SlangPlan,
		tensors: readonly Uint8Array[],
	): SlangRunner | Promise<SlangRunner>;
}

const defaultBackends: readonly SlangBackend[] = [{ name: "Vulkan", open: openVulkan }];

export interface SlangEncoder {
	device: string;
	embed(texts: string[], batchSize?: number): Promise<number[][]>;
	close(): void;
}

export class SlangUnavailableError extends Error {
	constructor(failures: readonly string[]) {
		super(`No usable Slang GPU backend: ${failures.join("; ")}`);
		this.name = "SlangUnavailableError";
	}
}

/** Copy the reusable GPU readback into the consumer's row while checking the pool kernel's normalization. */
function embeddingRow(vector: Float32Array, width: number): number[] {
	if (vector.length !== width) throw new Error(`Invalid Slang embedding width: ${vector.length}, expected ${width}`);
	const row: number[] = [];
	row.length = vector.length;
	let squares = 0;
	for (let i = 0; i < vector.length; i++) {
		const value = vector[i];
		row[i] = value;
		squares += value * value;
	}
	if (!Number.isFinite(squares) || Math.abs(squares - 1) > 1e-4) {
		throw new Error(`Invalid Slang embedding: squared norm ${squares}`);
	}
	return row;
}

export async function openSlangEncoder(
	library: string,
	modelPath: string,
	pooling: "cls" | "mean",
	backends: readonly SlangBackend[] = defaultBackends,
): Promise<SlangEncoder> {
	const weights = await loadSlangWeights(modelPath);
	const { width, maxRows, vocab } = weights;
	const tokenizer = await loadSlangTokenizer(modelPath, maxRows);
	const ids = new Uint32Array(maxRows);
	const failures: string[] = [];
	let next = 0;
	let runner: SlangRunner | undefined;
	let device = "";
	let closed = false;

	function assertOpen(): void {
		if (closed) throw new Error("Slang encoder is closed");
	}

	function record(label: string, error: unknown): void {
		failures.push(`${label}: ${error instanceof Error ? error.message : String(error)}`);
	}

	function release(): void {
		const current = runner;
		runner = undefined;
		current?.close();
	}

	// Share one packed checkpoint across initialization attempts, but never
	// keep its CPU copy around just in case the active device later fails.
	async function activate(model: SlangWeights): Promise<boolean> {
		// FP16 tables and biases must occupy whole 32-bit words for GPU copies and mapped buffers.
		if (model.width % 2 || model.intermediate % 2) {
			throw new Error("Slang requires even hidden and intermediate dimensions");
		}
		const plan = planEncoder(model, pooling);
		while (next < backends.length) {
			const { name, open } = backends[next++];
			let candidate: SlangRunner;
			try {
				candidate = await open(library, shader, plan, model.tensors);
			} catch (error) {
				record(name, error);
				if (closed) break;
				continue;
			}
			if (closed) {
				candidate.close();
				break;
			}
			model.tensors.length = 0;
			device = `${name}: ${candidate.device}`;
			runner = candidate;
			return true;
		}
		assertOpen();
		return false;
	}

	async function recover(error: unknown): Promise<void> {
		record(device, error);
		try {
			release();
		} catch (cleanupError) {
			record(`${device} cleanup`, cleanupError);
		}
		if (next < backends.length) {
			try {
				const model = await loadSlangWeights(modelPath);
				assertOpen();
				if (model.width !== width || model.maxRows !== maxRows || model.vocab !== vocab) {
					throw new Error("Slang model dimensions changed during recovery");
				}
				if (await activate(model)) return;
			} catch (reloadError) {
				assertOpen();
				record("Model reload", reloadError);
			}
		}
		throw new SlangUnavailableError(failures);
	}

	if (!(await activate(weights))) throw new Error(`Slang initialization failed: ${failures.join("; ")}`);
	return {
		get device() {
			return device;
		},
		async embed(texts, batchSize = 256) {
			assertOpen();
			if (!runner) throw new SlangUnavailableError(failures);
			if (!Number.isInteger(batchSize) || batchSize < 1) throw new RangeError(`Invalid batch size: ${batchSize}`);
			const rows: number[][] = [];
			rows.length = texts.length;
			for (let start = 0; start < texts.length; start += batchSize) {
				const batch = batchSize >= texts.length ? texts : texts.slice(start, start + batchSize);
				const encodings = await tokenizer.encodeBatch(batch);
				assertOpen();
				for (let i = 0; i < encodings.length; i++) {
					const tokens = encodings[i].getIds();
					if (!tokens.length || tokens.length > maxRows)
						throw new RangeError(`Invalid token count: ${tokens.length}`);
					for (let j = 0; j < tokens.length; j++) {
						const id = tokens[j];
						if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new RangeError(`Invalid token ID: ${id}`);
						ids[j] = id;
					}

					// Retry only the failed sequence, with the same validated IDs.
					for (;;) {
						try {
							const output = runner.forward(ids, tokens.length);
							const vector = output instanceof Float32Array ? output : await output;
							assertOpen();
							rows[start + i] = embeddingRow(vector, width);
							break;
						} catch (error) {
							assertOpen();
							await recover(error);
							assertOpen();
						}
					}
				}
			}
			return rows;
		},
		close() {
			closed = true;
			release();
		},
	};
}
