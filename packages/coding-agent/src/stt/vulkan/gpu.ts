import { compileSlang } from "@oh-my-soup/pi-mnemopi/core/slang-compiler";
import { slangLibraryPath } from "@oh-my-soup/pi-mnemopi/core/slang-path";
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
} from "@oh-my-soup/pi-mnemopi/core/slang-vulkan";
import { openDevice } from "@oh-my-soup/pi-mnemopi/core/vulkan-api";

export type Dispatch = (kernel: string, x: number, y: number, z: number, ...params: number[]) => void;

export interface SpeechGpu {
	readonly io: Float32Array;
	readonly name: string;
	run(record: (dispatch: Dispatch) => void, weightSet?: number): void;
	close(): void;
}

const PUSH_BYTES = 64;
const MAX_GROUPS = 65_535; // Vulkan's guaranteed per-axis limit, including the longest offline chunk.

// Keep the packed model and compiled modules out of the long-lived recording closures.
function prepare(
	scope: DisposableStack,
	weights: readonly (readonly Uint32Array[])[],
	scratchWords: number,
	ioWords: number,
	source: string,
	kernels: readonly string[],
) {
	const library = slangLibraryPath();
	if (!library) throw new Error("Slang compiler not found. Set SLANG_DIR to the SDK root or put slangc on PATH.");
	const sizes = weights.map(parts => parts.reduce((sum, part) => sum + part.byteLength, 0));
	const storageRanges = [Math.max(...sizes), scratchWords * 4, ioWords * 4];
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

	// One descriptor set per weight buffer. All share scratch, mapped IO and pipelines.
	const s = allocate(gpu, scope, storageRanges[1], STORAGE_BUFFER, DEVICE_LOCAL);
	const host = allocate(gpu, scope, storageRanges[2], STORAGE_BUFFER, HOST_COHERENT);
	const io = new Float32Array(map(gpu, scope, host));
	const layouts = new BigUint64Array(weights.length).fill(setLayout);
	const descriptors = descriptorSets(gpu, layouts, 3 * weights.length, 3, false);
	const sets: BigUint64Array[] = [];
	const queue = commands(gpu);
	for (const [index, parts] of weights.entries()) {
		const w = allocate(gpu, scope, sizes[index], STORAGE_BUFFER | 2, DEVICE_LOCAL); // TRANSFER_DST
		descriptors.bind(index, 0, 0, w.buffer, 0, w.size);
		descriptors.bind(index, 1, 1, s.buffer, 0, s.size);
		descriptors.bind(index, 2, 2, host.buffer, 0, host.size);
		descriptors.update(3);
		sets.push(descriptors.sets.subarray(index, index + 1));
		queue.upload(w, w.size, bytes => {
			const words = new Uint32Array(bytes.buffer, bytes.byteOffset, w.size / 4);
			let offset = 0;
			for (const part of parts) {
				words.set(part, offset);
				offset += part.length;
			}
		});
	}
	return { gpu, layout, pipelines, sets, io, queue };
}

export function openSpeechGpu(
	weights: Uint32Array | readonly (readonly Uint32Array[])[],
	scratchWords: number,
	ioWords: number,
	source: string,
	kernels: readonly string[],
): SpeechGpu {
	using startup = new DisposableStack();
	const { gpu, layout, pipelines, sets, io, queue } = prepare(
		startup,
		weights instanceof Uint32Array ? [[weights]] : weights,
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
		run(record, weightSet = 0) {
			if (resources.disposed) throw new Error("Speech GPU closed");
			if (recording) throw new Error("Speech GPU already recording");
			const set = sets[weightSet];
			if (!set) throw new RangeError(`Invalid speech weight set: ${weightSet}`);
			begin();
			vk.vkCmdBindDescriptorSets(command, 1, layout, 0, 1, set, 0, null);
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
