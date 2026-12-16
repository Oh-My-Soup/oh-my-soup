/// <reference types="@webgpu/types" />

import { createRequire } from "node:module";
import * as path from "node:path";
import {
	ensureRuntimeInstalled,
	getFastembedRuntimeDir,
	installRuntimeModuleResolver,
	resolveRuntimeModule,
} from "@oh-my-soup/pi-utils";
import { compileSlang } from "@oh-my-soup/pi-mnemopi/core/slang-compiler";
import {
	groupsY,
	type Kernel,
	kernels,
	type SlangPlan,
	type SlangRunner,
} from "@oh-my-soup/pi-mnemopi/core/slang-plan";

const DAWN_VERSION = "0.6.2";

interface GpuConstants {
	GPUBufferUsage: GPUBufferUsage;
	GPUMapMode: GPUMapMode;
}

interface DawnModule {
	create(options: string[]): GPU;
	globals: GpuConstants;
}

interface GpuRuntime {
	gpu: GPU;
	globals: GpuConstants;
}

async function loadGpu(): Promise<GpuRuntime> {
	const gpu = (globalThis.navigator as typeof globalThis.navigator & Partial<NavigatorGPU>)?.gpu;
	if (gpu) return { gpu, globals: { GPUBufferUsage, GPUMapMode } };

	const runtimeDir = await ensureRuntimeInstalled({
		runtimeDir: path.join(getFastembedRuntimeDir(), `webgpu-${DAWN_VERSION}`),
		install: { dependencies: { webgpu: DAWN_VERSION } },
	});
	const runtimeNodeModules = path.join(runtimeDir, "node_modules");
	const entry = resolveRuntimeModule(runtimeNodeModules, "webgpu");
	if (!entry) throw new Error(`Unable to resolve webgpu in ${runtimeDir}`);
	const uninstall = installRuntimeModuleResolver({ runtimeNodeModules });
	let dawn: DawnModule;
	try {
		dawn = createRequire(entry)(entry);
	} finally {
		uninstall();
	}
	const backend = process.platform === "win32" ? "d3d12" : process.platform === "darwin" ? "metal" : "vulkan";
	return { gpu: dawn.create([`backend=${backend}`]), globals: dawn.globals };
}

// Creation and dispatch errors are reported through scopes, not JS exceptions.
async function checked<T>(device: GPUDevice, run: () => T | Promise<T>): Promise<T> {
	device.pushErrorScope("out-of-memory");
	device.pushErrorScope("internal");
	device.pushErrorScope("validation");
	let result: T;
	let errors: (GPUError | null)[];
	try {
		result = await run();
	} finally {
		errors = await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()]);
	}
	for (const error of errors) {
		if (error) throw new Error(`WebGPU: ${error.message}`);
	}
	return result;
}

function prepare(
	device: GPUDevice,
	usage: GPUBufferUsage,
	plan: SlangPlan,
	tensors: readonly Uint8Array[],
	code: Record<Kernel, Uint8Array>,
) {
	const decoder = new TextDecoder();
	const pipelines = {} as Record<Kernel, GPUComputePipeline>;
	const layouts = {} as Record<Kernel, GPUBindGroupLayout>;
	for (const kernel of kernels) {
		const module = device.createShaderModule({ label: kernel, code: decoder.decode(code[kernel]) });
		// Dawn's asynchronous pipeline creation is unsafe in Bun workers.
		const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: kernel } });
		pipelines[kernel] = pipeline;
		layouts[kernel] = pipeline.getBindGroupLayout(0);
	}

	const buffers = plan.buffers.map((size, index) => {
		const tensor = tensors[index];
		let flags = usage.STORAGE;
		if (index === plan.inputs) flags |= usage.COPY_DST;
		if (index === plan.output) flags |= usage.COPY_SRC;
		const buffer = device.createBuffer({ size, usage: flags, mappedAtCreation: !!tensor });
		if (tensor) {
			// ONNX payloads need not start at a word boundary. Copy the exact byte view once.
			new Uint8Array(buffer.getMappedRange()).set(tensor);
			buffer.unmap();
		}
		return buffer;
	});
	const size = plan.passes[0].uniforms.byteLength;
	const alignment = device.limits.minUniformBufferOffsetAlignment;
	const stride = Math.ceil(size / alignment) * alignment;
	const uniforms = new Uint32Array((stride * plan.passes.length) / 4);
	const params = device.createBuffer({ size: uniforms.byteLength, usage: usage.UNIFORM | usage.COPY_DST });
	const passes = plan.passes.map(({ kernel, groupsX, groupsZ, bindings, uniforms: words }, i) => {
		const offset = i * stride;
		uniforms.set(words, offset / 4);
		const group = device.createBindGroup({
			layout: layouts[kernel],
			entries: [
				{ binding: 0, resource: { buffer: params, offset, size } },
				...bindings.map(([binding, index]) => ({ binding, resource: { buffer: buffers[index] } })),
			],
		});
		return { kernel, groupsX, groupsZ, pipeline: pipelines[kernel], group };
	});
	const result = new Float32Array(plan.width);
	const readback = device.createBuffer({ size: result.byteLength, usage: usage.MAP_READ | usage.COPY_DST });
	return {
		buffers,
		inputs: buffers[plan.inputs],
		output: buffers[plan.output],
		passes,
		params,
		uniforms,
		strideWords: stride / 4,
		readback,
		result,
	};
}

export async function openWebGpu(
	library: string,
	source: string,
	plan: SlangPlan,
	tensors: readonly Uint8Array[],
): Promise<SlangRunner> {
	// Dawn ties the native instance lifetime to the object returned by create().
	let runtime: GpuRuntime | undefined = await loadGpu();
	const adapter = await runtime.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter || adapter.info.isFallbackAdapter) throw new Error("No hardware WebGPU adapter");
	if (!adapter.features.has("shader-f16")) throw new Error("WebGPU adapter lacks shader-f16");
	const largest = Math.max(...plan.buffers);
	if (largest > adapter.limits.maxBufferSize || largest > adapter.limits.maxStorageBufferBindingSize) {
		throw new Error(`WebGPU adapter cannot bind a ${largest}-byte storage buffer`);
	}
	const { GPUBufferUsage: usage, GPUMapMode: mode } = runtime.globals;
	const device = await adapter.requestDevice({
		requiredFeatures: ["shader-f16"],
		requiredLimits: { maxBufferSize: largest, maxStorageBufferBindingSize: largest },
	});
	let lost: Error | undefined;
	void device.lost.then(info => {
		lost = new Error(`WebGPU device lost: ${info.message || info.reason}`);
	});
	try {
		const code = compileSlang(library, source, "wgsl");
		const state = await checked(device, () => prepare(device, usage, plan, tensors, code));
		if (lost) throw lost;
		const { inputs, output, passes, params, uniforms, strideWords, readback, result } = state;
		const { vendor, architecture, description } = adapter.info;
		let previousCount = -1;
		return {
			device: [vendor, architecture, description].filter(Boolean).join(" ") || "GPU",
			async forward(ids, count) {
				if (!runtime) throw new Error("WebGPU encoder is closed");
				if (lost) throw lost;
				await checked(device, async () => {
					device.queue.writeBuffer(inputs, 0, ids.buffer, ids.byteOffset, count * 4);
					if (count !== previousCount) {
						for (let i = 0; i < uniforms.length; i += strideWords) uniforms[i] = count;
						device.queue.writeBuffer(params, 0, uniforms);
						previousCount = count;
					}
					const encoder = device.createCommandEncoder();
					const compute = encoder.beginComputePass();
					for (const pass of passes) {
						compute.setPipeline(pass.pipeline);
						compute.setBindGroup(0, pass.group);
						compute.dispatchWorkgroups(pass.groupsX, groupsY(pass.kernel, count), pass.groupsZ);
					}
					compute.end();
					encoder.copyBufferToBuffer(output, 0, readback, 0, result.byteLength);
					device.queue.submit([encoder.finish()]);
					await readback.mapAsync(mode.READ);
					try {
						result.set(new Float32Array(readback.getMappedRange()));
					} finally {
						readback.unmap();
					}
				});
				if (lost) throw lost;
				return result;
			},
			close() {
				if (!runtime) return;
				for (const buffer of state.buffers) buffer.destroy();
				params.destroy();
				readback.destroy();
				device.destroy();
				runtime = undefined;
			},
		};
	} catch (error) {
		device.destroy();
		throw error;
	}
}
