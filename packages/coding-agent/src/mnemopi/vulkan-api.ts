import { dlopen, type Library, ptr } from "bun:ffi";

// Vulkan's 64-bit C ABI. Preserve all handle bits, including non-dispatchable
// handles which need not be addresses. Only pointers to host data use `ptr`.
const symbols = (() => {
	const h = "u64";
	const p = "ptr";
	const u = "u32";
	const result = "i32";
	const create = { args: [h, p, p, p], returns: result } as const;
	const destroy = { args: [h, h, p], returns: "void" } as const;
	return {
		vkCreateInstance: { args: [p, p, p], returns: result },
		vkDestroyInstance: { args: [h, p], returns: "void" },
		vkEnumeratePhysicalDevices: { args: [h, p, p], returns: result },
		vkGetPhysicalDeviceProperties: { args: [h, p], returns: "void" },
		vkGetPhysicalDeviceFeatures2: { args: [h, p], returns: "void" },
		vkGetPhysicalDeviceQueueFamilyProperties: { args: [h, p, p], returns: "void" },
		vkGetPhysicalDeviceMemoryProperties: { args: [h, p], returns: "void" },
		vkCreateDevice: create,
		vkDestroyDevice: { args: [h, p], returns: "void" },
		vkGetDeviceQueue: { args: [h, u, u, p], returns: "void" },
		vkCreateBuffer: create,
		vkDestroyBuffer: destroy,
		vkGetBufferMemoryRequirements: { args: [h, h, p], returns: "void" },
		vkAllocateMemory: create,
		vkFreeMemory: destroy,
		vkBindBufferMemory: { args: [h, h, h, "u64"], returns: result },
		vkMapMemory: { args: [h, h, "u64", "u64", u, p], returns: result },
		vkUnmapMemory: { args: [h, h], returns: "void" },
		vkCreateShaderModule: create,
		vkDestroyShaderModule: destroy,
		vkCreateDescriptorSetLayout: create,
		vkDestroyDescriptorSetLayout: destroy,
		vkCreatePipelineLayout: create,
		vkDestroyPipelineLayout: destroy,
		vkCreateComputePipelines: { args: [h, h, u, p, p, p], returns: result },
		vkDestroyPipeline: destroy,
		vkCreateDescriptorPool: create,
		vkDestroyDescriptorPool: destroy,
		vkAllocateDescriptorSets: { args: [h, p, p], returns: result },
		vkUpdateDescriptorSets: { args: [h, u, p, u, p], returns: "void" },
		vkCreateCommandPool: create,
		vkDestroyCommandPool: destroy,
		vkResetCommandPool: { args: [h, h, u], returns: result },
		vkAllocateCommandBuffers: { args: [h, p, p], returns: result },
		vkBeginCommandBuffer: { args: [h, p], returns: result },
		vkEndCommandBuffer: { args: [h], returns: result },
		vkCmdCopyBuffer: { args: [h, h, h, u, p], returns: "void" },
		vkCmdBindPipeline: { args: [h, u, h], returns: "void" },
		vkCmdBindDescriptorSets: { args: [h, u, h, u, u, p, u, p], returns: "void" },
		vkCmdPushConstants: { args: [h, h, u, u, u, p], returns: "void" },
		vkCmdDispatch: { args: [h, u, u, u], returns: "void" },
		vkCmdDispatchIndirect: { args: [h, h, "u64"], returns: "void" },
		vkCmdPipelineBarrier: { args: [h, u, u, u, u, p, u, p, u, p], returns: "void" },
		vkCreateFence: create,
		vkDestroyFence: destroy,
		vkQueueSubmit: { args: [h, u, p, h], returns: result },
		vkWaitForFences: { args: [h, u, p, u, "u64"], returns: result },
		vkResetFences: { args: [h, u, p], returns: result },
		vkDeviceWaitIdle: { args: [h], returns: result },
	} as const;
})();

type Vulkan = Library<typeof symbols>["symbols"];

export interface DeviceRequirements {
	float16: boolean;
	storageRanges: readonly number[];
	storageBindings: number;
	uniformBytes: number;
	pushBytes: number;
	groupCount: readonly [number, number, number];
	groupSize: readonly [number, number, number];
	invocations: number;
	sharedBytes: number;
}

export interface Device {
	vk: Vulkan;
	device: bigint;
	family: number;
	queue: bigint;
	memory: Buffer;
	name: string;
	uniformAlignment: number;
	storageAlignment: number;
	create(make: Vulkan["vkCreateBuffer"], destroy: Vulkan["vkDestroyBuffer"], info: Struct): bigint;
}

// Byte offsets follow vulkan_core.h. Keep pointees reachable for the entire
// native call: the GC cannot see references encoded as integer addresses.
export class Struct extends Uint8Array {
	readonly #view: DataView;
	#refs?: NodeJS.TypedArray[];

	constructor(size: number, type = 0) {
		super(size);
		this.#view = new DataView(this.buffer);
		this.u32(0, type);
	}

	u32(offset: number, value: number): this {
		this.#view.setUint32(offset, value, true);
		return this;
	}

	u64(offset: number, value: number | bigint): this {
		this.#view.setBigUint64(offset, BigInt(value), true);
		return this;
	}

	ref(offset: number, data: NodeJS.TypedArray, start = 0): this {
		(this.#refs ??= []).push(data);
		return this.u64(offset, ptr(data) + start);
	}
}

export function check(status: number, operation: string): void {
	if (status !== 0) throw new Error(`${operation} failed (VkResult ${status})`);
}

const apiVersion = (1 << 22) | (2 << 12); // Vulkan 1.2 promotes both half-precision features to core.

function supportsPlan(properties: Buffer, plan: DeviceRequirements): boolean {
	// VkPhysicalDeviceProperties.limits starts after the padded name and UUID.
	const limit = (offset: number) => properties.readUInt32LE(296 + offset);
	const storage = Math.min(limit(76), limit(108)); // per shader stage and per set
	return (
		properties.readUInt32LE(0) >= apiVersion &&
		plan.uniformBytes <= limit(24) &&
		plan.storageRanges.every(bytes => Number.isSafeInteger(bytes) && bytes > 0 && bytes <= limit(28)) &&
		plan.pushBytes <= limit(32) &&
		plan.storageBindings <= storage &&
		plan.sharedBytes <= limit(216) &&
		plan.groupCount.every((count, axis) => count <= limit(220 + axis * 4)) &&
		plan.invocations <= limit(232) &&
		plan.groupSize.every((size, axis) => size <= limit(236 + axis * 4))
	);
}

function halfFeatures() {
	const float16 = new Struct(24, 1000082000).u32(16, 1); // shaderFloat16
	const storage = new Struct(32, 1000083000).ref(8, float16).u32(16, 1); // storageBuffer16BitAccess
	return { storage, float16 };
}

function selectGpu(vk: Vulkan, instance: bigint, plan: DeviceRequirements) {
	const count = new Uint32Array(1);
	check(vk.vkEnumeratePhysicalDevices(instance, count, null), "vkEnumeratePhysicalDevices");
	if (!count[0]) throw new Error("No Vulkan devices");
	const devices = new BigUint64Array(count[0]);
	check(vk.vkEnumeratePhysicalDevices(instance, count, devices), "vkEnumeratePhysicalDevices");
	let fallback: { physical: bigint; family: number; properties: Buffer } | undefined;
	for (const physical of devices) {
		const properties = Buffer.alloc(824);
		vk.vkGetPhysicalDeviceProperties(physical, properties);
		const type = properties.readUInt32LE(16);
		if ((type !== 1 && type !== 2 && type !== 3) || !supportsPlan(properties, plan)) continue;
		if (plan.float16) {
			const { storage, float16 } = halfFeatures();
			vk.vkGetPhysicalDeviceFeatures2(physical, new Struct(240, 1000059000).ref(8, storage));
			if (!storage[16] || !float16[16]) continue;
		}
		vk.vkGetPhysicalDeviceQueueFamilyProperties(physical, count, null);
		const families = new Uint32Array(count[0] * 6);
		vk.vkGetPhysicalDeviceQueueFamilyProperties(physical, count, families);
		for (let family = 0; family < count[0]; family++) {
			if (!(families[family * 6] & 2)) continue; // VK_QUEUE_COMPUTE_BIT
			const gpu = { physical, family, properties };
			if (type === 2) return gpu; // Prefer a discrete GPU to an integrated or virtual GPU.
			fallback ??= gpu;
			break;
		}
	}
	if (fallback) return fallback;
	const required = plan.float16
		? "16-bit storage and shaderFloat16"
		: `${Math.max(...plan.storageRanges)}-byte storage buffers`;
	throw new Error(`No compatible Vulkan 1.2 compute GPU with ${required}`);
}

export function openDevice(scope: DisposableStack, plan: DeviceRequirements): Device {
	if (process.arch !== "x64" && process.arch !== "arm64") throw new Error("Vulkan requires a 64-bit host");
	const loader = process.platform === "win32" ? "vulkan-1.dll" : "libvulkan.so.1";
	const lib = dlopen(loader, symbols);
	scope.defer(() => lib.close());
	const vk = lib.symbols;
	const out = new BigUint64Array(1);
	const application = new Struct(48).u32(44, apiVersion);
	check(vk.vkCreateInstance(new Struct(64, 1).ref(24, application), null, out), "vkCreateInstance");
	const instance = out[0];
	scope.defer(() => vk.vkDestroyInstance(instance, null));
	const { physical, family, properties } = selectGpu(vk, instance, plan);
	const queueInfo = new Struct(40, 2)
		.u32(20, family)
		.u32(24, 1)
		.ref(32, new Float32Array([1]));
	const deviceInfo = new Struct(72, 3).u32(20, 1).ref(24, queueInfo);
	if (plan.float16) deviceInfo.ref(8, halfFeatures().storage);
	check(vk.vkCreateDevice(physical, deviceInfo, null, out), "vkCreateDevice");
	const device = out[0];
	scope.defer(() => vk.vkDestroyDevice(device, null));
	vk.vkGetDeviceQueue(device, family, 0, out);
	const queue = out[0];
	const memory = Buffer.alloc(520);
	vk.vkGetPhysicalDeviceMemoryProperties(physical, memory);

	function create(make: Vulkan["vkCreateBuffer"], destroy: Vulkan["vkDestroyBuffer"], info: Struct): bigint {
		check(make(device, info, null, out), make.name);
		const handle = out[0];
		scope.defer(() => destroy(device, handle, null));
		return handle;
	}

	return {
		vk,
		device,
		family,
		queue,
		memory,
		create,
		name: properties.toString("utf8", 20, properties.indexOf(0, 20)),
		uniformAlignment: Number(properties.readBigUInt64LE(296 + 320)),
		storageAlignment: Number(properties.readBigUInt64LE(296 + 328)),
	};
}
