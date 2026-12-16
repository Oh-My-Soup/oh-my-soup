import * as fs from "node:fs";
import * as path from "node:path";
import { pipeline } from "node:stream/promises";
import {
	$env,
	$flag,
	fetchWithRetry,
	getTinyModelsCacheDir,
	isEnoent,
	isRecord,
	withFileLock,
} from "@oh-my-soup/pi-utils";
import type { WorkerProgressEvent } from "../subprocess/worker-runtime";
import { replaceFileWithRetry } from "../utils/atomic-file";

export type ModelProgress = (event: Omit<WorkerProgressEvent<string>, "modelKey">) => void;

export interface Checkpoint {
	has(name: string): boolean;
	shape(name: string): readonly number[];
	/** Fresh mutable storage, never shared with the file or another call. */
	get(name: string, shape?: readonly number[]): Float32Array;
}

const DOWNLOAD_TIMEOUT_MS = 30 * 60_000;
const DEFAULT_WEIGHTS = "model.safetensors";
const INDEX = `${DEFAULT_WEIGHTS}.index.json`;
const MAX_HEADER_BYTES = 100_000_000;

class MissingModelFile extends Error {}

// Shard paths come from untrusted JSON. Use the same components for the URL and
// the cache, excluding encoded separators, drive letters and Windows aliases.
function validatePath(value: string): void {
	for (const part of value.split("/")) {
		if (
			!/^[-\w][-\w.]*$/.test(part) ||
			part.endsWith(".") ||
			/^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(part)
		) {
			throw new Error(`Invalid model path: ${value}`);
		}
	}
}

async function cachedFile(repo: string, filename: string): Promise<string | undefined> {
	validatePath(repo);
	validatePath(filename);
	let target = path.resolve(getTinyModelsCacheDir());
	const parts = `${repo}/${filename}`.split("/");
	try {
		for (const [i, part] of parts.entries()) {
			target = path.join(target, part);
			const stat = await fs.promises.lstat(target);
			if (i === parts.length - 1 ? !stat.isFile() : !stat.isDirectory()) {
				throw new Error(`Unsafe model cache path: ${target}`);
			}
		}
		return target;
	} catch (error) {
		if (isEnoent(error)) return undefined;
		throw error;
	}
}

/** Resolve a single Hub file on demand. Readers never see a partially written file. */
export async function modelFile(repo: string, filename: string, progress?: ModelProgress): Promise<string> {
	const cached = await cachedFile(repo, filename);
	if (cached) return cached;
	if ($flag("HF_HUB_OFFLINE") || $flag("TRANSFORMERS_OFFLINE")) {
		throw new Error(`Model file ${repo}/${filename} not cached and downloads disabled offline`);
	}
	const target = path.resolve(getTinyModelsCacheDir(), repo, filename);
	await fs.promises.mkdir(path.dirname(target), { recursive: true });
	return withFileLock(
		target,
		async () => {
			const existing = await cachedFile(repo, filename);
			if (existing) return existing;
			const base = ($env.HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");
			const response = await fetchWithRetry(`${base}/${repo}/resolve/main/${filename}`, {
				headers: $env.HF_TOKEN ? { Authorization: `Bearer ${$env.HF_TOKEN}` } : undefined,
				signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
				timeout: false,
			});
			if (response.status !== 200 || !response.body) {
				await response.body?.cancel();
				const message = `Failed to download ${repo}/${filename}: HTTP ${response.status}`;
				throw response.status === 404 ? new MissingModelFile(message) : new Error(message);
			}
			const length = response.headers.has("content-encoding") ? null : response.headers.get("content-length");
			const total = length === null ? undefined : Number(length);
			const part = `${target}.${crypto.randomUUID()}.part`;
			const file = { name: repo, file: filename };
			progress?.({ status: "initiate", ...file });
			progress?.({ status: "download", ...file, total });
			try {
				const sink = fs.createWriteStream(part, { flags: "wx" });
				let body = response.body;
				if (progress) {
					let loaded = 0;
					let next = 0;
					body = body.pipeThrough(
						new TransformStream<Uint8Array, Uint8Array>({
							transform(chunk, controller) {
								loaded += chunk.byteLength;
								const now = Date.now();
								if (now >= next || loaded === total) {
									progress({
										status: "progress",
										...file,
										loaded,
										total,
										progress: total ? (100 * loaded) / total : undefined,
									});
									next = now + 100;
								}
								controller.enqueue(chunk);
							},
						}),
					);
				}
				await pipeline(body, sink);
				if (!sink.bytesWritten || (total !== undefined && sink.bytesWritten !== total)) {
					throw new Error(`Incomplete download of ${repo}/${filename}`);
				}
				await replaceFileWithRetry(part, target);
			} catch (error) {
				await fs.promises.rm(part, { force: true });
				throw error;
			}
			progress?.({ status: "done", ...file });
			return target;
		},
		{ retries: DOWNLOAD_TIMEOUT_MS / 1_000, retryDelayMs: 1_000 },
	);
}

interface Tensor {
	file: string;
	dtype: "F32" | "BF16" | "F16";
	shape: readonly number[];
	start: number;
	end: number;
}

function parseTensor(file: string, name: string, entry: unknown, base: number, size: number): Tensor {
	if (!isRecord(entry)) throw new Error(`Invalid tensor descriptor for ${name}`);
	const { dtype, shape, data_offsets: offsets } = entry;
	if (dtype !== "F32" && dtype !== "F16" && dtype !== "BF16") {
		throw new Error(`Unsupported dtype ${dtype} for ${name}`);
	}
	if (!Array.isArray(shape)) throw new Error(`Invalid shape for ${name}`);
	let bytes = dtype === "F32" ? 4 : 2;
	for (const dim of shape) {
		if (!Number.isSafeInteger(dim) || dim < 0) throw new Error(`Invalid shape for ${name}`);
		bytes *= dim;
		if (!Number.isSafeInteger(bytes)) {
			throw new Error(`Invalid shape for ${name}`);
		}
	}
	if (!Array.isArray(offsets) || offsets.length !== 2 || !offsets.every(Number.isSafeInteger)) {
		throw new Error(`Invalid offsets for ${name}`);
	}
	const [start, end] = offsets;
	if (start < 0 || end > size - base || end - start !== bytes) throw new Error(`Invalid byte range for ${name}`);
	return { file, dtype, shape: Object.freeze(shape), start: base + start, end: base + end };
}

async function readShard(file: string, tensors: Map<string, Tensor>, expected?: ReadonlySet<string>): Promise<void> {
	const source = Bun.file(file);
	const size = source.size;
	const prefix = await source.slice(0, 8).arrayBuffer();
	if (prefix.byteLength !== 8 || !Number.isSafeInteger(size)) throw new Error(`Invalid safetensors file: ${file}`);
	const length = Number(new DataView(prefix).getBigUint64(0, true));
	const base = 8 + length;
	if (length < 2 || length > MAX_HEADER_BYTES || base > size) throw new Error(`Invalid header length in ${file}`);
	const bytes = await source.slice(8, base).bytes();
	const header: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
	if (!isRecord(header)) throw new Error(`Invalid safetensors header in ${file}`);
	const layout: Tensor[] = [];
	for (const [name, entry] of Object.entries(header)) {
		if (name === "__metadata__") {
			if (!isRecord(entry) || !Object.values(entry).every(value => typeof value === "string")) {
				throw new Error(`Invalid metadata in ${file}`);
			}
			continue;
		}
		if (tensors.has(name) || (expected && !expected.has(name))) {
			throw new Error(`Unexpected tensor ${name} in ${file}`);
		}
		const tensor = parseTensor(file, name, entry, base, size);
		tensors.set(name, tensor);
		layout.push(tensor);
	}
	if (expected && expected.size !== layout.length) throw new Error(`Missing indexed tensors in ${file}`);
	// Offsets are relative to the end of the header. The payload must be fully
	// indexed, in any key order, with no overlaps, holes or trailing bytes.
	layout.sort((a, b) => a.start - b.start || a.end - b.end);
	let offset = base;
	for (const tensor of layout) {
		if (tensor.start !== offset) throw new Error(`Non-contiguous tensor layout in ${file}`);
		offset = tensor.end;
	}
	if (offset !== size) throw new Error(`Unindexed bytes in ${file}`);
}

// Bun supports binary16 arrays; the workspace lib target predates their declaration.
declare const Float16Array: new (buffer: ArrayBuffer, offset: number, length: number) => ArrayLike<number>;

function readTensor({ file, dtype, start, end }: Tensor): Float32Array {
	const length = end - start;
	const out = new Float32Array(length / (dtype === "F32" ? 4 : 2));
	if (!length) return out;
	// Positional reads work on Windows as well as Unix, including offsets beyond
	// 2 GiB. Bound each syscall, read directly into the result and close eagerly.
	const fd = fs.openSync(file, "r");
	try {
		let offset = 0;
		while (offset < length) {
			const chunk = new Uint8Array(out.buffer, offset, Math.min(length - offset, 64 * 1024 * 1024));
			const read = fs.readSync(fd, chunk, 0, chunk.byteLength, start + offset);
			if (!read) throw new Error(`Truncated tensor in ${file}`);
			offset += read;
		}
	} finally {
		fs.closeSync(fd);
	}
	// Expand in reverse so writes cannot clobber unread 16-bit values.
	if (dtype === "BF16") {
		const src = new Uint16Array(out.buffer, 0, out.length);
		const bits = new Uint32Array(out.buffer);
		for (let i = out.length - 1; i >= 0; i--) bits[i] = src[i] << 16;
	} else if (dtype === "F16") {
		const src = new Float16Array(out.buffer, 0, out.length);
		for (let i = out.length - 1; i >= 0; i--) out[i] = src[i];
	}
	return out;
}

async function readIndex(
	repo: string,
	file: string,
	tensors: Map<string, Tensor>,
	progress?: ModelProgress,
): Promise<void> {
	const index: unknown = await Bun.file(file).json();
	if (!isRecord(index) || !isRecord(index.weight_map)) throw new Error(`Invalid checkpoint index in ${file}`);
	const shards = new Map<string, Set<string>>();
	for (const [name, shard] of Object.entries(index.weight_map)) {
		if (typeof shard !== "string" || !shard.endsWith(".safetensors")) throw new Error(`Invalid shard for ${name}`);
		validatePath(shard);
		let names = shards.get(shard);
		if (!names) {
			names = new Set();
			shards.set(shard, names);
		}
		names.add(name);
	}
	if (!shards.size) throw new Error(`Empty checkpoint index in ${file}`);
	for (const [shard, expected] of shards) {
		await readShard(await modelFile(repo, shard, progress), tensors, expected);
	}
}

export async function loadCheckpoint(
	repo: string,
	progress?: ModelProgress,
	filename = DEFAULT_WEIGHTS,
): Promise<Checkpoint> {
	const tensors = new Map<string, Tensor>();
	const cached = await cachedFile(repo, filename);
	let index = !cached && filename === DEFAULT_WEIGHTS ? await cachedFile(repo, INDEX) : undefined;
	if (!index) {
		try {
			await readShard(cached ?? (await modelFile(repo, filename, progress)), tensors);
		} catch (error) {
			if (filename !== DEFAULT_WEIGHTS || !(error instanceof MissingModelFile)) throw error;
			index = await modelFile(repo, INDEX, progress);
		}
	}
	if (index) await readIndex(repo, index, tensors, progress);

	function lookup(name: string): Tensor {
		const tensor = tensors.get(name);
		if (!tensor) throw new Error(`Missing tensor ${name} in ${repo}/${filename}`);
		return tensor;
	}
	return {
		has: name => tensors.has(name),
		shape: name => lookup(name).shape,
		get(name, shape) {
			const tensor = lookup(name);
			if (shape && (shape.length !== tensor.shape.length || shape.some((dim, i) => dim !== tensor.shape[i]))) {
				throw new Error(`Invalid shape for ${name}: expected [${shape}], got [${tensor.shape}]`);
			}
			return readTensor(tensor);
		},
	};
}
