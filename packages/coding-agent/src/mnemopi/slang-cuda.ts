import { CString, dlopen, type Library, toArrayBuffer } from "bun:ffi";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { acquireFileLock, type FileLockHandle, getFastembedRuntimeDir, isEnoent, logger } from "@oh-my-soup/pi-utils";
import { writeFileAtomically } from "../utils/atomic-file";
import { compileSlang } from "@oh-my-soup/pi-mnemopi/core/slang-compiler";
import {
	groupsY,
	type Kernel,
	kernels,
	type SlangPlan,
	type SlangRunner,
} from "@oh-my-soup/pi-mnemopi/core/slang-plan";

const symbols = {
	cuInit: { args: ["u32"], returns: "i32" },
	cuGetErrorString: { args: ["i32", "buffer"], returns: "i32" },
	cuDeviceGetCount: { args: ["buffer"], returns: "i32" },
	cuDeviceGet: { args: ["buffer", "i32"], returns: "i32" },
	cuDeviceGetName: { args: ["buffer", "i32", "i32"], returns: "i32" },
	cuCtxCreate_v2: { args: ["buffer", "u32", "i32"], returns: "i32" },
	cuCtxDestroy_v2: { args: ["ptr"], returns: "i32" },
	cuModuleLoadData: { args: ["buffer", "buffer"], returns: "i32" },
	cuModuleGetFunction: { args: ["buffer", "ptr", "buffer"], returns: "i32" },
	cuModuleGetGlobal_v2: { args: ["buffer", "buffer", "ptr", "buffer"], returns: "i32" },
	cuMemAlloc_v2: { args: ["buffer", "u64"], returns: "i32" },
	cuMemAllocHost_v2: { args: ["buffer", "u64"], returns: "i32" },
	cuMemcpyHtoD_v2: { args: ["u64", "buffer", "u64"], returns: "i32" },
	cuMemcpyHtoDAsync_v2: { args: ["u64", "buffer", "u64", "ptr"], returns: "i32" },
	cuMemcpyDtoH_v2: { args: ["buffer", "u64", "u64"], returns: "i32" },
	cuLaunchKernel: {
		args: ["ptr", "u32", "u32", "u32", "u32", "u32", "u32", "u32", "ptr", "ptr", "ptr"],
		returns: "i32",
	},
} as const;

type Cuda = Library<typeof symbols>["symbols"];

// One entry for all models: shapes and weights are bound at dispatch, not compiled into PTX.
// The digest covers the compile inputs and every NUL-terminated module, in entry-point order.
async function loadPtx(library: string, source: string): Promise<Record<Kernel, Uint8Array>> {
	const dir = getFastembedRuntimeDir();
	const file = path.join(dir, "slang-encoder.ptx");
	const compiler = Bun.file(library);
	const identity = JSON.stringify([
		1,
		kernels,
		library,
		compiler.size,
		compiler.lastModified,
		process.env.CUDA_PATH,
		process.env.CUDA_HOME,
	]);
	const checksum = (bytes: Uint8Array) =>
		new Bun.CryptoHasher("sha256").update(identity).update(source).update(bytes).digest();
	const digestSize = 32;

	async function read() {
		try {
			const bytes = await fs.readFile(file);
			const payload = bytes.subarray(digestSize);
			if (!checksum(payload).equals(bytes.subarray(0, digestSize))) return;
			const modules = {} as Record<Kernel, Uint8Array>;
			let offset = 0;
			for (const kernel of kernels) {
				const end = payload.indexOf(0, offset);
				if (end <= offset) return;
				modules[kernel] = payload.subarray(offset, end + 1);
				offset = end + 1;
			}
			if (offset === payload.length) return modules;
		} catch (error) {
			if (!isEnoent(error)) logger.debug("CUDA PTX cache read failed", { error });
		}
	}

	const hit = await read();
	if (hit) return hit;
	let lock: FileLockHandle;
	try {
		await fs.mkdir(dir, { recursive: true, mode: 0o700 });
		lock = await acquireFileLock(file);
	} catch (error) {
		logger.debug("CUDA PTX cache unavailable", { error });
		return compileSlang(library, source, "ptx");
	}
	try {
		// A concurrent worker may have filled the cache while we waited.
		const cached = await read();
		if (cached) return cached;
		const modules = compileSlang(library, source, "ptx");
		const entry = Buffer.concat([Buffer.alloc(digestSize), ...kernels.map(kernel => modules[kernel])]);
		entry.set(checksum(entry.subarray(digestSize)));
		await writeFileAtomically(file, entry).catch(error => logger.debug("CUDA PTX cache write failed", { error }));
		return modules;
	} finally {
		lock.release();
	}
}

function check(cu: Cuda, status: number, operation: string): void {
	if (status === 0) return;
	const message = new BigUint64Array(1);
	const detail = cu.cuGetErrorString(status, message) === 0 && message[0] ? `: ${new CString(message[0])}` : "";
	throw new Error(`${operation} failed (CUDA ${status})${detail}`);
}

// encoder.slang PTX reflection: each StructuredBuffer is { device pointer, size_t elementCount }.
const PARAM_BYTES = 216;
const BINDING_OFFSETS = [0, 16, 40, 56, 72, 88, 112, 128, 144, 168, 184];
const UNIFORM_OFFSETS = [32, 36, 104, 160, 164, 200, 204, 208, 212];

function prepare(
	cu: Cuda,
	ptx: Record<Kernel, Uint8Array>,
	plan: SlangPlan,
	tensors: readonly Uint8Array[],
): SlangRunner["forward"] {
	const handles = {} as Record<Kernel, { fn: bigint; params: bigint }>;
	const out = new BigUint64Array(1);
	const size = new BigUint64Array(1);
	const globalName = Buffer.from("SLANG_globalParams\0");
	for (const kernel of kernels) {
		check(cu, cu.cuModuleLoadData(out, ptx[kernel]), `cuModuleLoadData(${kernel})`);
		const module = out[0];
		check(cu, cu.cuModuleGetFunction(out, module, Buffer.from(`${kernel}\0`)), `cuModuleGetFunction(${kernel})`);
		const fn = out[0];
		check(cu, cu.cuModuleGetGlobal_v2(out, size, module, globalName), `cuModuleGetGlobal(${kernel})`);
		if (size[0] !== BigInt(PARAM_BYTES)) {
			throw new Error(`${kernel}: expected ${PARAM_BYTES} bytes for SLANG_globalParams, got ${size[0]}`);
		}
		handles[kernel] = { fn, params: out[0] };
	}

	const buffers = plan.buffers.map((bytes, index) => {
		check(cu, cu.cuMemAlloc_v2(out, bytes), "cuMemAlloc");
		const address = out[0];
		if (index < tensors.length) {
			check(cu, cu.cuMemcpyHtoD_v2(address, tensors[index], bytes), "cuMemcpyHtoD(weights)");
		}
		return address;
	});
	const input = buffers[plan.inputs];
	const output = buffers[plan.output];
	const result = new Float32Array(plan.width);

	// Keep a distinct pinned source per dispatch. No source is reused until the blocking readback.
	const bytes = PARAM_BYTES * plan.passes.length;
	check(cu, cu.cuMemAllocHost_v2(out, bytes), "cuMemAllocHost");
	const pinned = toArrayBuffer(out[0], 0, bytes);
	new Uint8Array(pinned).fill(0);
	const passes = plan.passes.map(({ kernel, groupsX, groupsZ, bindings, uniforms }, index) => {
		const block = new DataView(pinned, index * PARAM_BYTES, PARAM_BYTES);
		for (const [binding, buffer] of bindings) {
			const offset = BINDING_OFFSETS[binding - 1];
			const stride = binding <= 3 || binding === 7 ? 4 : 2;
			block.setBigUint64(offset, buffers[buffer], true);
			block.setBigUint64(offset + 8, BigInt(plan.buffers[buffer] / stride), true);
		}
		for (let i = 1; i < UNIFORM_OFFSETS.length; i++) block.setUint32(UNIFORM_OFFSETS[i], uniforms[i], true);
		const blockX = kernel === "dense" ? 16 : 128;
		const blockY = kernel === "dense" ? 16 : 1;
		return { kernel, groupsX, groupsZ, blockX, blockY, block, ...handles[kernel] };
	});

	return (ids, count) => {
		check(cu, cu.cuMemcpyHtoD_v2(input, ids, count * 4), "cuMemcpyHtoD(ids)");
		// The private context's default stream orders each constant update after the previous kernel.
		for (const { kernel, groupsX, groupsZ, blockX, blockY, block, fn, params } of passes) {
			block.setUint32(UNIFORM_OFFSETS[0], count, true);
			check(cu, cu.cuMemcpyHtoDAsync_v2(params, block, PARAM_BYTES, null), "cuMemcpyHtoDAsync(params)");
			check(
				cu,
				cu.cuLaunchKernel(fn, groupsX, groupsY(kernel, count), groupsZ, blockX, blockY, 1, 0, null, null, null),
				kernel,
			);
		}
		check(cu, cu.cuMemcpyDtoH_v2(result, output, result.byteLength), "cuMemcpyDtoH(output)");
		return result;
	};
}

export async function openCuda(
	library: string,
	source: string,
	plan: SlangPlan,
	tensors: readonly Uint8Array[],
): Promise<SlangRunner> {
	const driver = dlopen(process.platform === "win32" ? "nvcuda.dll" : "libcuda.so.1", symbols);
	const cu = driver.symbols;
	let context = 0n;
	// cuCtxCreate pushes a private context on this worker. Destroying it pops the context and
	// releases all its modules, device allocations and cuMemAllocHost allocations, even on partial setup.
	function destroy(): void {
		if (!context) return;
		const handle = context;
		context = 0n;
		check(cu, cu.cuCtxDestroy_v2(handle), "cuCtxDestroy");
	}
	function close(): void {
		if (!context) return;
		try {
			destroy();
		} finally {
			driver.close();
		}
	}
	try {
		check(cu, cu.cuInit(0), "cuInit");
		const count = new Int32Array(1);
		check(cu, cu.cuDeviceGetCount(count), "cuDeviceGetCount");
		if (!count[0]) throw new Error("No CUDA devices");
		const ptx = await loadPtx(library, source);
		const device = new Int32Array(1);
		const name = Buffer.alloc(256);
		const out = new BigUint64Array(1);
		for (let ordinal = 0; ; ordinal++) {
			try {
				check(cu, cu.cuDeviceGet(device, ordinal), "cuDeviceGet");
				check(cu, cu.cuDeviceGetName(name, name.length, device[0]), "cuDeviceGetName");
				check(cu, cu.cuCtxCreate_v2(out, 0, device[0]), "cuCtxCreate");
				context = out[0];
				const run = prepare(cu, ptx, plan, tensors);
				return {
					device: name.toString("utf8", 0, name.indexOf(0)),
					forward(ids, rows) {
						if (!context) throw new Error("CUDA runner is closed");
						try {
							return run(ids, rows);
						} catch (error) {
							close();
							throw error;
						}
					},
					close,
				};
			} catch (error) {
				destroy();
				if (ordinal + 1 === count[0]) throw error;
			}
		}
	} catch (error) {
		driver.close();
		throw error;
	}
}
