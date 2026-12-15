import {
	dlopen,
	type FFIFunction,
	type FFITypeOrString,
	linkSymbols,
	type Pointer,
	ptr,
	read,
	toArrayBuffer,
} from "bun:ffi";

// Windows x64: the first three fields of a GUID are little-endian integers.
function iid(value: string): Buffer {
	const bytes = Buffer.from(value.replaceAll("-", ""), "hex");
	bytes.writeUInt32LE(bytes.readUInt32BE(0), 0);
	bytes.writeUInt16LE(bytes.readUInt16BE(4), 4);
	bytes.writeUInt16LE(bytes.readUInt16BE(6), 6);
	return bytes;
}

// Zero-based slots in the SDK's C vtables, including IUnknown. A COM call
// passes the interface pointer as the first argument on the Windows x64 ABI.
function method<R extends FFITypeOrString, const A extends FFITypeOrString[]>(
	object: bigint,
	slot: number,
	returns: R,
	...args: A
) {
	return { ptr: read.ptr(read.ptr(object), slot * 8) as Pointer, args: ["ptr", ...args] as const, returns };
}

function bind<T extends Record<string, FFIFunction>>(scope: DisposableStack, methods: T) {
	const lib = linkSymbols(methods);
	scope.defer(() => lib.close());
	return lib.symbols;
}

function check(status: number, operation: string): void {
	if (status < 0) throw new Error(`${operation} failed (HRESULT 0x${(status >>> 0).toString(16)})`);
}

export function openDevice(scope: DisposableStack): Device {
	if (process.platform !== "win32" || process.arch !== "x64") throw new Error("D3D12 requires Windows x64");
	const dxgi = dlopen("dxgi.dll", { CreateDXGIFactory1: { args: ["ptr", "ptr"], returns: "i32" } });
	scope.defer(() => dxgi.close());
	const d3d = dlopen("d3d12.dll", {
		D3D12CreateDevice: { args: ["ptr", "u32", "ptr", "ptr"], returns: "i32" },
		D3D12SerializeRootSignature: { args: ["ptr", "u32", "ptr", "ptr"], returns: "i32" },
	});
	scope.defer(() => d3d.close());

	// Capture each returned interface before reusing the out parameter. Release
	// implementations can differ even for objects with the same interface IID.
	const out = new BigUint64Array(1);
	function take(status: number, operation: string, owner = scope): bigint {
		check(status, operation);
		const handle = out[0];
		const { Release } = bind(owner, { Release: method(handle, 2, "u32") });
		owner.defer(() => Release(handle));
		return handle;
	}

	using enumeration = new DisposableStack();
	const factoryId = iid("c1b6694f-ff09-44a9-b03c-77900a0a1d17"); // IDXGIFactory6
	const adapterId = iid("29038f61-3839-4626-91fd-086879011a05"); // IDXGIAdapter1
	const deviceId = iid("189819f1-1db6-4b57-be54-1821339b85f7");
	const factory = take(dxgi.symbols.CreateDXGIFactory1(factoryId, out), "CreateDXGIFactory1", enumeration);
	const { EnumAdapterByGpuPreference } = bind(enumeration, {
		EnumAdapterByGpuPreference: method(factory, 29, "i32", "u32", "u32", "ptr", "ptr"),
	});
	const desc = Buffer.alloc(312); // DXGI_ADAPTER_DESC1
	for (let index = 0; ; index++) {
		using probe = new DisposableStack();
		const hr = EnumAdapterByGpuPreference(factory, index, 2, adapterId, out); // HIGH_PERFORMANCE
		if (hr >>> 0 === 0x887a0002) throw new Error("No D3D12 GPU with Shader Model 6.2 and native 16-bit support");
		const adapter = take(hr, "EnumAdapterByGpuPreference", probe);
		const { GetDesc1 } = bind(probe, { GetDesc1: method(adapter, 10, "i32", "ptr") });
		check(GetDesc1(adapter, desc), "GetDesc1");
		if (desc.readUInt32LE(304) & 2) continue; // DXGI_ADAPTER_FLAG_SOFTWARE
		const status = d3d.symbols.D3D12CreateDevice(adapter, 0xb000, deviceId, out); // FEATURE_LEVEL_11_0
		if (status < 0) continue;
		using candidate = new DisposableStack();
		const device = take(status, "D3D12CreateDevice", candidate);
		const { CheckFeatureSupport } = bind(probe, {
			CheckFeatureSupport: method(device, 13, "i32", "u32", "ptr", "u32"),
		});
		const model = new Uint32Array([0x62]);
		const options4 = new Uint32Array(3);
		if (CheckFeatureSupport(device, 7, model, model.byteLength) < 0 || model[0] < 0x62) continue;
		if (CheckFeatureSupport(device, 23, options4, options4.byteLength) < 0 || !options4[2]) continue;
		scope.use(candidate.move());
		const name = desc.toString("utf16le", 0, 256).split("\0", 1)[0];
		return new Device(scope, device, name, out, take, d3d.symbols.D3D12SerializeRootSignature);
	}
}

export class Device {
	readonly dx;

	constructor(
		scope: DisposableStack,
		readonly device: bigint,
		readonly name: string,
		readonly out: BigUint64Array,
		readonly take: (status: number, operation: string, owner?: DisposableStack) => bigint,
		readonly serialize: (desc: Buffer, version: number, blob: BigUint64Array, errors: null) => number,
	) {
		this.dx = bind(scope, {
			CreateCommandQueue: method(device, 8, "i32", "ptr", "ptr", "ptr"),
			CreateCommandAllocator: method(device, 9, "i32", "u32", "ptr", "ptr"),
			CreateComputePipelineState: method(device, 11, "i32", "ptr", "ptr", "ptr"),
			CreateCommandList: method(device, 12, "i32", "u32", "u32", "ptr", "ptr", "ptr", "ptr"),
			CreateRootSignature: method(device, 16, "i32", "u32", "ptr", "u64", "ptr", "ptr"),
			CreateCommittedResource: method(device, 27, "i32", "ptr", "u32", "ptr", "u32", "ptr", "ptr", "ptr"),
			CreateFence: method(device, 36, "i32", "u64", "u32", "ptr", "ptr"),
			GetDeviceRemovedReason: method(device, 37, "i32"),
			CreateCommandSignature: method(device, 41, "i32", "ptr", "ptr", "ptr", "ptr"),
		});
	}
}

export function createRootSignature({ serialize, dx, device, out, take }: Device, desc: Buffer): bigint {
	using temp = new DisposableStack();
	const blob = take(serialize(desc, 1, out, null), "D3D12SerializeRootSignature", temp);
	const { GetBufferPointer, GetBufferSize } = bind(temp, {
		GetBufferPointer: method(blob, 3, "ptr"),
		GetBufferSize: method(blob, 4, "u64"),
	});
	const id = iid("c54a6b66-72df-4ee8-8be5-a946a1429214");
	return take(
		dx.CreateRootSignature(device, 0, GetBufferPointer(blob), GetBufferSize(blob), id, out),
		"CreateRootSignature",
	);
}

export function createCommandSignature({ dx, device, out, take }: Device, root: bigint, desc: Buffer): bigint {
	const id = iid("c36a797c-ec80-4f0a-8985-a7b2475082d1");
	return take(dx.CreateCommandSignature(device, desc, root, id, out), "CreateCommandSignature");
}

export function createPipeline(
	{ dx, device, out, take }: Device,
	root: bigint,
	code: Uint8Array,
	kernel: string,
): bigint {
	// D3D12_COMPUTE_PIPELINE_STATE_DESC holds an inline D3D12_SHADER_BYTECODE.
	// Keep its pointee reachable while the driver reads the DXIL container.
	const desc = Object.assign(new BigUint64Array(7), { code });
	desc[0] = root;
	desc[1] = BigInt(ptr(code));
	desc[2] = BigInt(code.byteLength);
	const id = iid("765a30f3-f624-4c6f-a828-ace948622445");
	return take(dx.CreateComputePipelineState(device, desc, id, out), `CreateComputePipelineState(${kernel})`);
}

export function allocate(
	{ dx, device, out, take }: Device,
	scope: DisposableStack,
	kind: "weights" | "scratch" | "upload" | "readback",
	bytes: number,
) {
	const upload = kind === "upload";
	const readback = kind === "readback";
	const heap = new Uint32Array([upload ? 2 : readback ? 3 : 1, 0, 0, 1, 1]);
	const state = upload ? 0xac3 : readback ? 0x400 : 0; // GENERIC_READ, COPY_DEST, COMMON
	const desc = Buffer.alloc(56); // D3D12_RESOURCE_DESC
	desc.writeUInt32LE(1, 0); // BUFFER
	desc.writeBigUInt64LE(BigInt(bytes), 16);
	desc.writeUInt32LE(1, 24); // Height
	desc.writeUInt16LE(1, 28); // DepthOrArraySize
	desc.writeUInt16LE(1, 30); // MipLevels
	desc.writeUInt32LE(1, 36); // SampleDesc.Count
	desc.writeUInt32LE(1, 44); // ROW_MAJOR
	if (kind === "scratch") desc.writeUInt32LE(4, 48); // ALLOW_UNORDERED_ACCESS
	const id = iid("696442be-a72e-4059-bc79-5b5c98040fad");
	const hr = dx.CreateCommittedResource(device, heap, 0, desc, state, null, id, out);
	const handle = take(hr, `CreateCommittedResource(${kind}, ${bytes})`, scope);
	return {
		handle,
		address() {
			const { GetGPUVirtualAddress } = bind(scope, { GetGPUVirtualAddress: method(handle, 11, "u64") });
			const address = GetGPUVirtualAddress(handle);
			if (!address) throw new Error("D3D12 buffer has no GPU virtual address");
			return address;
		},
		map() {
			const { Map, Unmap } = bind(scope, {
				Map: method(handle, 8, "i32", "u32", "ptr", "ptr"),
				Unmap: method(handle, 9, "void", "u32", "ptr"),
			});
			const empty = new BigUint64Array(2);
			check(Map(handle, 0, upload ? empty : null, out), "Map");
			scope.defer(() => Unmap(handle, 0, readback ? empty : null));
			return toArrayBuffer(out[0], 0, bytes);
		},
	};
}

export function commands({ dx, device, out, take }: Device, scope: DisposableStack) {
	const compute = 2; // D3D12_COMMAND_LIST_TYPE_COMPUTE
	const queueId = iid("0ec870a6-5d7e-4c22-8cfc-5baae07616ed");
	const allocatorId = iid("6102dee4-af59-4b09-b999-b44d73f09b24");
	const listId = iid("5b160d0f-ac1b-4185-8ba8-b3ae42a5a455");
	const fenceId = iid("0a753dcf-c4d8-4b91-adf6-be5a60d95a76");
	const desc = new Uint32Array([compute, 0, 0, 0]);
	const queue = take(dx.CreateCommandQueue(device, desc, queueId, out), "CreateCommandQueue");
	const allocator = take(dx.CreateCommandAllocator(device, compute, allocatorId, out), "CreateCommandAllocator");
	const list = take(dx.CreateCommandList(device, 0, compute, allocator, null, listId, out), "CreateCommandList");
	const fence = take(dx.CreateFence(device, 0, 0, fenceId, out), "CreateFence");
	const lists = new BigUint64Array([list]);
	const cmd = bind(scope, {
		ExecuteCommandLists: method(queue, 10, "void", "u32", "ptr"),
		Signal: method(queue, 14, "i32", "ptr", "u64"),
		GetCompletedValue: method(fence, 8, "u64"),
		SetEventOnCompletion: method(fence, 9, "i32", "u64", "ptr"),
		ResetAllocator: method(allocator, 8, "i32"),
		Close: method(list, 9, "i32"),
		Reset: method(list, 10, "i32", "ptr", "ptr"),
		CopyResource: method(list, 17, "void", "ptr", "ptr"),
		SetPipelineState: method(list, 25, "void", "ptr"),
		ResourceBarrier: method(list, 26, "void", "u32", "ptr"),
		SetComputeRootSignature: method(list, 29, "void", "ptr"),
		SetComputeRootShaderResourceView: method(list, 39, "void", "u32", "u64"),
		SetComputeRootUnorderedAccessView: method(list, 41, "void", "u32", "u64"),
		ExecuteIndirect: method(list, 59, "void", "ptr", "u32", "ptr", "u64", "ptr", "u64"),
	});
	let value = 0;
	return {
		cmd,
		list,
		finish() {
			check(cmd.Close(list), "Close command list");
		},
		reset() {
			check(cmd.ResetAllocator(allocator), "Reset command allocator");
			check(cmd.Reset(list, allocator, null), "Reset command list");
		},
		submit() {
			cmd.ExecuteCommandLists(queue, 1, lists);
			check(cmd.Signal(queue, fence, ++value), "Signal");
			// A null event makes the fence wait synchronous on this model's worker.
			const status = cmd.SetEventOnCompletion(fence, value, null);
			if (status < 0) {
				// A failed event allocation must not free resources still in flight.
				while (cmd.GetCompletedValue(fence) < value) Bun.sleepSync(1);
				check(status, "SetEventOnCompletion");
			}
			check(dx.GetDeviceRemovedReason(device), "D3D12 device");
		},
	};
}
