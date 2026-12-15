import { ptr, toArrayBuffer } from "bun:ffi";
import { compileSlang } from "./slang-compiler";
import { groupsY, type Kernel, type SlangPlan, type SlangRunner } from "./slang-plan";
import { check, type Device, openDevice, Struct } from "./vulkan-api";

export const DEVICE_LOCAL = 1;
export const HOST_COHERENT = 2 | 4; // HOST_VISIBLE | HOST_COHERENT
const HOST_CACHED = 8;
export const STORAGE_BUFFER = 0x20;
export const COMPUTE_SHADER = 0x20;
const COMPUTE_STAGE = 0x800;
const SHADER_READ = 0x20;
const SHADER_WRITE = 0x40;
const UNIFORM = 6;
const STORAGE = 7;
const UNIFORM_BYTES = 48;

interface Allocation {
	buffer: bigint;
	memory: bigint;
	size: number;
	coherent: boolean;
}

// Pack many descriptor ranges into one buffer per memory domain. Each buffer
// gets a dedicated allocation at offset zero, satisfying its own alignment.
export function allocate(
	gpu: Device,
	scope: DisposableStack,
	size: number,
	usage: number,
	required: number,
): Allocation {
	const { vk, device, memory } = gpu;
	const info = new Struct(56, 12).u64(24, size).u32(32, usage);
	const out = new BigUint64Array(1);
	check(vk.vkCreateBuffer(device, info, null, out), "vkCreateBuffer");
	const buffer = out[0];
	let allocation = 0n;
	scope.defer(() => {
		vk.vkDestroyBuffer(device, buffer, null);
		if (allocation) vk.vkFreeMemory(device, allocation, null);
	});
	const requirements = Buffer.alloc(24);
	vk.vkGetBufferMemoryRequirements(device, buffer, requirements);
	const bytes = requirements.readBigUInt64LE(0);
	const allowed = requirements.readUInt32LE(16);
	// Leave host-visible VRAM for uploads and mapped I/O rather than consuming the BAR for scratch.
	const scratch = required === DEVICE_LOCAL && usage === STORAGE_BUFFER;
	const preferred = required === DEVICE_LOCAL ? HOST_COHERENT : HOST_CACHED;
	let type = -1;
	let flags = 0;
	for (let i = 0; i < memory.readUInt32LE(0); i++) {
		if (!(allowed & (1 << i))) continue;
		const properties = memory.readUInt32LE(4 + i * 8);
		if ((properties & required) !== required || properties & 0xf0) continue; // lazy, protected or AMD extension
		const heap = memory.readUInt32LE(8 + i * 8);
		if (memory.readBigUInt64LE(264 + heap * 16) < bytes) continue;
		const best = scratch ? !(properties & 2) : (properties & preferred) === preferred;
		if (type >= 0 && !best) continue;
		type = i;
		flags = properties;
		if (best) break;
	}
	if (type < 0) throw new Error(`No Vulkan memory type for ${bytes} bytes with flags ${required}`);
	const request = new Struct(32, 5).u64(16, bytes).u32(24, type);
	check(vk.vkAllocateMemory(device, request, null, out), "vkAllocateMemory");
	allocation = out[0];
	check(vk.vkBindBufferMemory(device, buffer, allocation, 0), "vkBindBufferMemory");
	return { buffer, memory: allocation, size, coherent: (flags & HOST_COHERENT) === HOST_COHERENT };
}

export function map(gpu: Device, scope: DisposableStack, { memory, size }: Allocation): ArrayBuffer {
	const { vk, device } = gpu;
	const address = new BigUint64Array(1);
	check(vk.vkMapMemory(device, memory, 0, size, 0, address), "vkMapMemory");
	scope.defer(() => vk.vkUnmapMemory(device, memory));
	return toArrayBuffer(address[0], 0, size);
}

interface Pipeline {
	setLayout: bigint;
	layout: bigint;
	pipeline: bigint;
}

// Parameters use either a uniform at binding 0 or a compute push-constant range.
export function buildLayout({ vk, create }: Device, storage: readonly number[], pushBytes = 0) {
	const uniform = pushBytes ? 0 : 1;
	// VkDescriptorSetLayoutBinding: binding, type, count, stages, immutable samplers.
	const count = uniform + storage.length;
	const bindings = new Struct(count * 24);
	for (let i = 0; i < count; i++) {
		const offset = i * 24;
		bindings.u32(offset, i < uniform ? 0 : storage[i - uniform]).u32(offset + 4, i < uniform ? UNIFORM : STORAGE);
		bindings.u32(offset + 8, 1).u32(offset + 12, COMPUTE_SHADER);
	}
	const setLayout = create(
		vk.vkCreateDescriptorSetLayout,
		vk.vkDestroyDescriptorSetLayout,
		new Struct(32, 32).u32(20, count).ref(24, bindings),
	);
	const info = new Struct(48, 30).u32(20, 1).ref(24, new BigUint64Array([setLayout]));
	if (pushBytes) info.u32(32, 1).ref(40, new Uint32Array([COMPUTE_SHADER, 0, pushBytes]));
	const layout = create(vk.vkCreatePipelineLayout, vk.vkDestroyPipelineLayout, info);
	return { setLayout, layout };
}

export function buildPipeline(
	{ vk, device }: Device,
	scope: DisposableStack,
	layout: bigint,
	code: Uint8Array,
): bigint {
	const moduleInfo = new Struct(40, 16).u64(24, code.byteLength).ref(32, code);
	const out = new BigUint64Array(1);
	check(vk.vkCreateShaderModule(device, moduleInfo, null, out), "vkCreateShaderModule");
	const shader = out[0];
	try {
		// VkComputePipelineCreateInfo.stage is an inline VkPipelineShaderStageCreateInfo.
		const info = new Struct(96, 29).u32(24, 18).u32(44, COMPUTE_SHADER).u64(48, shader);
		info.ref(56, Buffer.from("main\0")).u64(72, layout);
		check(vk.vkCreateComputePipelines(device, 0n, 1, info, null, out), "vkCreateComputePipelines");
		const pipeline = out[0];
		scope.defer(() => vk.vkDestroyPipeline(device, pipeline, null));
		return pipeline;
	} finally {
		vk.vkDestroyShaderModule(device, shader, null);
	}
}

function prepareSets(
	gpu: Device,
	scope: DisposableStack,
	plan: SlangPlan,
	code: Record<Kernel, Uint8Array>,
	maxBindings: number,
) {
	let storageCount = 0;
	const count = plan.passes.length;
	const layouts = new BigUint64Array(count);
	const pipelines = new Map<Kernel, Pipeline>();
	for (let i = 0; i < count; i++) {
		const pass = plan.passes[i];
		let pipeline = pipelines.get(pass.kernel);
		if (!pipeline) {
			const { setLayout, layout } = buildLayout(
				gpu,
				pass.bindings.map(([binding]) => binding),
			);
			pipeline = { setLayout, layout, pipeline: buildPipeline(gpu, scope, layout, code[pass.kernel]) };
			pipelines.set(pass.kernel, pipeline);
		}
		layouts[i] = pipeline.setLayout;
		storageCount += pass.bindings.length;
	}
	return { pipelines, ...descriptorSets(gpu, layouts, storageCount, maxBindings, true) };
}

export function descriptorSets(
	{ vk, device, create }: Device,
	layouts: BigUint64Array,
	storageCount: number,
	maxBindings: number,
	uniform: boolean,
) {
	const count = layouts.length;
	const sizes = new Uint32Array(uniform ? [UNIFORM, count, STORAGE, storageCount] : [STORAGE, storageCount]);
	const pool = create(
		vk.vkCreateDescriptorPool,
		vk.vkDestroyDescriptorPool,
		new Struct(40, 33)
			.u32(20, count)
			.u32(24, sizes.length / 2)
			.ref(32, sizes),
	);
	const sets = new BigUint64Array(count);
	const info = new Struct(40, 34).u64(16, pool).u32(24, count).ref(32, layouts);
	check(vk.vkAllocateDescriptorSets(device, info, sets), "vkAllocateDescriptorSets");

	// Reuse one array of VkWriteDescriptorSet and its VkDescriptorBufferInfo records.
	const capacity = maxBindings + Number(uniform);
	const writes = new Struct(64 * capacity);
	const ranges = new Struct(24 * capacity);
	for (let i = 0; i < capacity; i++) {
		const offset = i * 64;
		writes
			.u32(offset, 35)
			.u32(offset + 32, 1)
			.u32(offset + 36, uniform && !i ? UNIFORM : STORAGE);
		writes.ref(offset + 48, ranges, i * 24);
	}
	function bind(set: number, index: number, binding: number, buffer: bigint, start: number, bytes: number) {
		const w = index * 64;
		const r = index * 24;
		writes.u64(w + 16, sets[set]).u32(w + 24, binding);
		ranges
			.u64(r, buffer)
			.u64(r + 8, start)
			.u64(r + 16, bytes);
	}
	function update(length: number) {
		vk.vkUpdateDescriptorSets(device, length, writes, 0, null);
	}
	return { sets, bind, update };
}

export function commands(gpu: Device) {
	const { vk, device, queue, family, create } = gpu;
	const pool = create(vk.vkCreateCommandPool, vk.vkDestroyCommandPool, new Struct(24, 39).u32(20, family));
	const fence = create(vk.vkCreateFence, vk.vkDestroyFence, new Struct(24, 8));
	const fences = new BigUint64Array([fence]);
	const buffers = new BigUint64Array(1);
	const info = new Struct(32, 40).u64(16, pool).u32(28, 1);
	check(vk.vkAllocateCommandBuffers(device, info, buffers), "vkAllocateCommandBuffers");
	const submitInfo = new Struct(72, 4).u32(40, 1).ref(48, buffers);
	const command = buffers[0];
	const beginInfo = new Struct(32, 42);
	const next = new Struct(24, 46).u32(16, SHADER_WRITE).u32(20, SHADER_READ | SHADER_WRITE);
	const readback = new Struct(24, 46).u32(16, SHADER_WRITE).u32(20, 0x2000); // HOST_READ
	let recorded = false;
	function begin(reusable = false) {
		if (recorded) check(vk.vkResetCommandPool(device, pool, 0), "vkResetCommandPool");
		recorded = true;
		check(vk.vkBeginCommandBuffer(command, beginInfo.u32(16, reusable ? 0 : 1)), "vkBeginCommandBuffer");
	}
	function barrier() {
		vk.vkCmdPipelineBarrier(command, COMPUTE_STAGE, COMPUTE_STAGE, 0, 1, next, 0, null, 0, null);
	}
	function end() {
		vk.vkCmdPipelineBarrier(command, COMPUTE_STAGE, 0x4000, 0, 1, readback, 0, null, 0, null);
		check(vk.vkEndCommandBuffer(command), "vkEndCommandBuffer");
	}
	function submit() {
		check(vk.vkQueueSubmit(queue, 1, submitInfo, fence), "vkQueueSubmit");
		let completed = false;
		try {
			check(vk.vkWaitForFences(device, 1, fences, 1, 0xffff_ffff_ffff_ffffn), "vkWaitForFences");
			completed = true;
		} finally {
			if (!completed) vk.vkDeviceWaitIdle(device);
		}
		check(vk.vkResetFences(device, 1, fences), "vkResetFences");
	}
	function upload(local: Allocation, size: number, fill: (bytes: Uint8Array) => void) {
		// Small BARs cannot necessarily map the model. In that case stage only
		// the tensor prefix once; all scratch traffic still stays in VRAM.
		using transfer = new DisposableStack();
		const src = local.coherent ? local : allocate(gpu, transfer, size, 1, HOST_COHERENT); // TRANSFER_SRC
		fill(new Uint8Array(map(gpu, transfer, src), 0, size));
		if (src === local) return;
		begin();
		vk.vkCmdCopyBuffer(command, src.buffer, local.buffer, 1, new Struct(24).u64(16, size));
		const ready = new Struct(24, 46).u32(16, 0x1000).u32(20, SHADER_READ); // TRANSFER_WRITE
		vk.vkCmdPipelineBarrier(command, 0x1000, COMPUTE_STAGE, 0, 1, ready, 0, null, 0, null);
		check(vk.vkEndCommandBuffer(command), "vkEndCommandBuffer");
		submit();
	}
	return { command, begin, barrier, end, submit, upload };
}

function align(bytes: number, alignment: number): number {
	return Math.ceil(bytes / alignment) * alignment;
}

export function openVulkan(
	library: string,
	source: string,
	plan: SlangPlan,
	tensors: readonly Uint8Array[],
): SlangRunner {
	using startup = new DisposableStack();
	const groupCount: [number, number, number] = [0, 0, 0];
	let storageBindings = 0;
	for (const pass of plan.passes) {
		storageBindings = Math.max(storageBindings, pass.bindings.length);
		groupCount[0] = Math.max(groupCount[0], pass.groupsX);
		groupCount[1] = Math.max(groupCount[1], groupsY(pass.kernel, plan.maxRows));
		groupCount[2] = Math.max(groupCount[2], pass.groupsZ);
	}
	const gpu = openDevice(startup, {
		float16: true,
		storageRanges: plan.buffers,
		storageBindings,
		uniformBytes: UNIFORM_BYTES,
		pushBytes: 0,
		groupCount,
		groupSize: [128, 16, 1], // linear: 16x16; reductions: 128x1
		invocations: 256,
		sharedBytes: (1024 + 128) * 4,
	});
	const { vk, storageAlignment } = gpu;
	const code = compileSlang(library, source, "spirv");
	const { sets, pipelines, bind, update } = prepareSets(gpu, startup, plan, code, storageBindings);
	// Each coherent slot holds the uniform block followed by VkDispatchIndirectCommand.
	// Input IDs and the pooled vector share this mapping, but not a descriptor range.
	const stride = align(UNIFORM_BYTES + 12, gpu.uniformAlignment);
	let hostBytes = plan.passes.length * stride;
	let localBytes = 0;
	let tensorBytes = 0;
	const offsets = new Uint32Array(plan.buffers.length);
	for (let i = 0; i < plan.buffers.length; i++) {
		if (i === plan.inputs || i === plan.output) {
			offsets[i] = align(hostBytes, storageAlignment);
			hostBytes = offsets[i] + plan.buffers[i];
		} else {
			offsets[i] = align(localBytes, storageAlignment);
			localBytes = offsets[i] + plan.buffers[i];
			if (i < tensors.length) tensorBytes = localBytes;
		}
	}
	const local = allocate(gpu, startup, localBytes, STORAGE_BUFFER | 2, DEVICE_LOCAL); // TRANSFER_DST
	const control = allocate(gpu, startup, hostBytes, STORAGE_BUFFER | 0x10 | 0x100, HOST_COHERENT); // UNIFORM | INDIRECT
	const mapped = map(gpu, startup, control);
	const words = new Uint32Array(mapped);
	const input = new Uint32Array(mapped, offsets[plan.inputs], plan.maxRows);
	const output = new Float32Array(mapped, offsets[plan.output], plan.width);
	const { command, begin, barrier, end, submit, upload } = commands(gpu);
	upload(local, tensorBytes, bytes => {
		for (let i = 0; i < tensors.length; i++) bytes.set(tensors[i], offsets[i]);
	});
	begin(true);
	for (let i = 0; i < plan.passes.length; i++) {
		const pass = plan.passes[i];
		const { layout, pipeline } = pipelines.get(pass.kernel)!;
		const start = i * stride;
		words.set(pass.uniforms, start / 4);
		const indirect = start + UNIFORM_BYTES;
		words[indirect / 4] = pass.groupsX;
		words[indirect / 4 + 2] = pass.groupsZ;
		bind(i, 0, 0, control.buffer, start, UNIFORM_BYTES);
		for (let j = 0; j < pass.bindings.length; j++) {
			const [binding, index] = pass.bindings[j];
			const buffer = index === plan.inputs || index === plan.output ? control.buffer : local.buffer;
			bind(i, j + 1, binding, buffer, offsets[index], plan.buffers[index]);
		}
		update(pass.bindings.length + 1);
		if (i) barrier();
		vk.vkCmdBindPipeline(command, 1, pipeline);
		vk.vkCmdBindDescriptorSets(command, 1, layout, 0, 1, ptr(sets, i * 8), 0, null);
		vk.vkCmdDispatchIndirect(command, control.buffer, indirect);
	}
	end();

	const resources = startup.move();
	let previousRows = 0;
	return {
		device: gpu.name,
		forward(ids, count) {
			if (resources.disposed) throw new Error("Vulkan encoder closed");
			for (let i = 0; i < count; i++) input[i] = ids[i];
			if (previousRows !== count) {
				for (let i = 0; i < plan.passes.length; i++) {
					const base = (i * stride) / 4;
					words[base] = count;
					words[base + UNIFORM_BYTES / 4 + 1] = groupsY(plan.passes[i].kernel, count);
				}
				previousRows = count;
			}
			// Submission makes prior coherent host writes visible to indirect and shader reads.
			submit();
			return output;
		},
		close() {
			resources.dispose();
		},
	};
}
