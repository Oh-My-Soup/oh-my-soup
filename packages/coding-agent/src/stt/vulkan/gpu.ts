import { compileSlang } from "../../mnemopi/slang-compiler";
import { slangLibraryPath } from "../../mnemopi/slang-path";
import {
	allocate,
	buildLayout,
	buildPipeline,
	commands,
	COMPUTE_SHADER,
	descriptorSets,
	DEVICE_LOCAL,
	HOST_COHERENT,
	map,
	STORAGE_BUFFER,
} from "../../mnemopi/slang-vulkan";
import { openDevice } from "../../mnemopi/vulkan-api";

export type Dispatch = (kernel: string, x: number, y: number, z: number, ...params: number[]) => void;

export interface SpeechGpu {
	readonly io: Float32Array;
	readonly name: string;
	run(record: (dispatch: Dispatch) => void): void;
	close(): void;
}

const PUSH_BYTES = 64;
const MAX_GROUPS = 65_535; // Vulkan's guaranteed per-axis limit, including the longest offline chunk.

// Keep the packed model and compiled modules out of the long-lived recording closures.
function prepare(
	scope: DisposableStack,
	weights: Uint32Array,
	scratchWords: number,
	ioWords: number,
	source: string,
	kernels: readonly string[],
) {
	const library = slangLibraryPath();
	if (!library) throw new Error("Slang compiler not found. Set SLANG_DIR to the SDK root or put slangc on PATH.");
	const storageRanges = [weights.byteLength, scratchWords * 4, ioWords * 4];
	const gpu = openDevice(scope, {
		float16: false,
		storageRanges,
		storageBindings: storageRanges.length,
		uniformBytes: 0,
		pushBytes: PUSH_BYTES,
		groupCount: [MAX_GROUPS, MAX_GROUPS, MAX_GROUPS],
		groupSize: [128, 1, 1],
		invocations: 128,
		sharedBytes: 16 * 1024,
	});
	const { setLayout, layout } = buildLayout(gpu, [0, 1, 2], PUSH_BYTES);
	const code = compileSlang(library, source, "spirv", kernels);
	const pipelines = new Map<string, bigint>();
	for (const kernel of kernels) pipelines.set(kernel, buildPipeline(gpu, scope, layout, code[kernel]));

	// A single set and pipeline layout serve every kernel. Only IO stays mapped.
	const w = allocate(gpu, scope, storageRanges[0], STORAGE_BUFFER | 2, DEVICE_LOCAL); // TRANSFER_DST
	const s = allocate(gpu, scope, storageRanges[1], STORAGE_BUFFER, DEVICE_LOCAL);
	const host = allocate(gpu, scope, storageRanges[2], STORAGE_BUFFER, HOST_COHERENT);
	const io = new Float32Array(map(gpu, scope, host));
	const { sets, bind, update } = descriptorSets(gpu, new BigUint64Array([setLayout]), 3, 3, false);
	bind(0, 0, 0, w.buffer, 0, w.size);
	bind(0, 1, 1, s.buffer, 0, s.size);
	bind(0, 2, 2, host.buffer, 0, host.size);
	update(3);
	const queue = commands(gpu);
	queue.upload(w, w.size, bytes => bytes.set(new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength)));
	return { gpu, layout, pipelines, sets, io, queue };
}

export function openSpeechGpu(
	weights: Uint32Array,
	scratchWords: number,
	ioWords: number,
	source: string,
	kernels: readonly string[],
): SpeechGpu {
	using startup = new DisposableStack();
	const { gpu, layout, pipelines, sets, io, queue } = prepare(
		startup,
		weights,
		scratchWords,
		ioWords,
		source,
		kernels,
	);
	const { vk, name } = gpu;
	const { command, begin, barrier, end, submit } = queue;
	const push = new Uint32Array(PUSH_BYTES / 4);
	let recording = false;
	const dispatch: Dispatch = (kernel, x, y, z, ...params) => {
		if (!recording) throw new Error("Speech dispatch outside a recording");
		const pipeline = pipelines.get(kernel);
		if (!pipeline) throw new Error(`Unknown speech kernel: ${kernel}`);
		if (x >>> 0 !== x || y >>> 0 !== y || z >>> 0 !== z || x > MAX_GROUPS || y > MAX_GROUPS || z > MAX_GROUPS) {
			throw new Error(`Invalid workgroup count for ${kernel}: ${x} × ${y} × ${z}`);
		}
		push.set(params);
		push.fill(0, params.length);
		// The first barrier also covers writes to persistent state from the preceding submission.
		barrier();
		vk.vkCmdBindPipeline(command, 1, pipeline);
		vk.vkCmdPushConstants(command, layout, COMPUTE_SHADER, 0, PUSH_BYTES, push);
		vk.vkCmdDispatch(command, x, y, z);
	};
	const resources = startup.move();
	return {
		io,
		name,
		run(record) {
			if (resources.disposed) throw new Error("Speech GPU closed");
			if (recording) throw new Error("Speech GPU already recording");
			begin();
			vk.vkCmdBindDescriptorSets(command, 1, layout, 0, 1, sets, 0, null);
			recording = true;
			try {
				record(dispatch);
			} finally {
				recording = false;
			}
			// Submit publishes coherent host writes. The final host-read barrier and fence make IO readable here.
			end();
			submit();
		},
		close() {
			if (recording) throw new Error("Cannot close the speech GPU while recording");
			resources.dispose();
		},
	};
}
