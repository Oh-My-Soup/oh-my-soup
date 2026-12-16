import { ptr } from "bun:ffi";
import {
	allocate,
	commands,
	createCommandSignature,
	createPipeline,
	createRootSignature,
	type Device,
	openDevice,
} from "./dx12-api";
import { compileSlang } from "@oh-my-soup/pi-mnemopi/core/slang-compiler";
import {
	groupsY,
	type Kernel,
	kernels,
	type SlangPlan,
	type SlangRunner,
} from "@oh-my-soup/pi-mnemopi/core/slang-plan";

const CONSTANTS = 9;
const STRIDE = CONSTANTS + 3; // DWORDs: b0, then D3D12_DISPATCH_ARGUMENTS
const UAV = 0x8;
const NON_PIXEL_SHADER_RESOURCE = 0x40;
const COPY_SOURCE = 0x800;

function signatures(gpu: Device) {
	// D3D12_ROOT_SIGNATURE_DESC followed by 12 D3D12_ROOT_PARAMETERs. Keep
	// the plan's binding numbers as root indices: b0, t0, u0, t1 through t9.
	const desc = Buffer.alloc(40 + 12 * 32);
	desc.writeUInt32LE(12, 0);
	desc.writeBigUInt64LE(BigInt(ptr(desc, 40)), 8);
	desc.writeUInt32LE(1, 40); // ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
	desc.writeUInt32LE(CONSTANTS, 40 + 16);
	for (let binding = 1; binding <= 11; binding++) {
		const offset = 40 + binding * 32;
		desc.writeUInt32LE(binding === 2 ? 4 : 3, offset); // UAV or SRV
		desc.writeUInt32LE(binding <= 2 ? 0 : binding - 2, offset + 8);
	}
	const root = createRootSignature(gpu, desc);

	// ExecuteIndirect supplies the changing root constants and dispatch size
	// without rebuilding the entire command list for each sequence length.
	const indirect = Buffer.alloc(24 + 2 * 16);
	indirect.writeUInt32LE(STRIDE * 4, 0);
	indirect.writeUInt32LE(2, 4);
	indirect.writeBigUInt64LE(BigInt(ptr(indirect, 24)), 8);
	indirect.writeUInt32LE(5, 24); // CONSTANT, root index 0, destination offset 0
	indirect.writeUInt32LE(CONSTANTS, 24 + 12);
	indirect.writeUInt32LE(2, 40); // DISPATCH
	return { root, signature: createCommandSignature(gpu, root, indirect) };
}

export function openDx12(
	library: string,
	source: string,
	plan: SlangPlan,
	tensors: readonly Uint8Array[],
): SlangRunner {
	using startup = new DisposableStack();
	const gpu = openDevice(startup);
	const { root, signature } = signatures(gpu);
	const code = compileSlang(library, source, "dxil");
	const pipelines = {} as Record<Kernel, bigint>;
	for (const kernel of kernels) pipelines[kernel] = createPipeline(gpu, root, code[kernel], kernel);
	const { cmd, list, finish, submit, reset } = commands(gpu, startup);

	// Root descriptors have no bounds checks. The loader validates shapes and
	// token IDs; align each half table separately, including the final tail.
	if (tensors.length !== plan.inputs) throw new Error("Incomplete D3D12 weight set");
	const addresses = new BigUint64Array(plan.buffers.length);
	let bytes = 0;
	for (let i = 0; i < tensors.length; i++) {
		const size = tensors[i].byteLength;
		if (!size || size % 2 || size !== plan.buffers[i]) throw new Error(`Invalid FP16 tensor ${i}`);
		addresses[i] = BigInt(bytes);
		bytes += Math.ceil(size / 16) * 16;
	}
	const weights = allocate(gpu, startup, "weights", bytes);
	{
		using transfer = new DisposableStack();
		const staging = allocate(gpu, transfer, "upload", bytes);
		const data = new Uint8Array(staging.map());
		const base = weights.address();
		for (let i = 0; i < tensors.length; i++) {
			data.set(tensors[i], Number(addresses[i]));
			addresses[i] += base;
		}
		// The buffer promotes to COPY_DEST and decays to COMMON at completion,
		// so the later compute list can promote it for shader reads.
		cmd.CopyResource(list, weights.handle, staging.handle);
		finish();
		submit();
		reset();
	}

	// GENERIC_READ covers both indirect arguments and the IDs SRV. Each
	// argument record is 48 bytes, keeping the IDs base 16-byte aligned.
	const argWords = plan.passes.length * STRIDE;
	const upload = allocate(gpu, startup, "upload", argWords * 4 + plan.buffers[plan.inputs]);
	const words = new Uint32Array(upload.map());
	addresses[plan.inputs] = upload.address() + BigInt(argWords * 4);
	const readback = allocate(gpu, startup, "readback", plan.buffers[plan.output]);
	const output = new Float32Array(readback.map());
	const scratch = new BigUint64Array(plan.buffers.length);
	for (let i = plan.inputs + 1; i < plan.buffers.length; i++) {
		const local = allocate(gpu, startup, "scratch", plan.buffers[i]);
		scratch[i] = local.handle;
		addresses[i] = local.address();
	}

	// Each scratch buffer starts in COMMON on every replay (buffer state
	// decay). UAV -> SRV and SRV -> UAV transitions order producer/consumer
	// accesses, including residual reads spanning multiple dispatches.
	const states = new Uint32Array(scratch.length);
	const barriers = Buffer.alloc((scratch.length - plan.inputs - 1) * 32);
	let pending = 0;
	function transition(index: number, state: number): void {
		if (states[index] === state) return;
		const offset = pending++ * 32; // D3D12_RESOURCE_BARRIER, TRANSITION, subresource 0
		barriers.writeBigUInt64LE(scratch[index], offset + 8);
		barriers.writeUInt32LE(states[index], offset + 20);
		barriers.writeUInt32LE(state, offset + 24);
		states[index] = state;
	}
	cmd.SetComputeRootSignature(list, root);
	for (let i = 0; i < plan.passes.length; i++) {
		const { kernel, bindings, uniforms, groupsX, groupsZ } = plan.passes[i];
		const start = i * STRIDE;
		for (let j = 1; j < CONSTANTS; j++) words[start + j] = uniforms[j];
		words[start + CONSTANTS] = groupsX;
		words[start + CONSTANTS + 2] = groupsZ;
		cmd.SetPipelineState(list, pipelines[kernel]);
		for (const [binding, index] of bindings) {
			if (binding === 2) {
				transition(index, UAV);
				cmd.SetComputeRootUnorderedAccessView(list, binding, addresses[index]);
			} else {
				if (index > plan.inputs) transition(index, NON_PIXEL_SHADER_RESOURCE);
				cmd.SetComputeRootShaderResourceView(list, binding, addresses[index]);
			}
		}
		if (pending) cmd.ResourceBarrier(list, pending, barriers);
		pending = 0;
		cmd.ExecuteIndirect(list, signature, 1, upload.handle, start * 4, null, 0);
	}
	transition(plan.output, COPY_SOURCE);
	cmd.ResourceBarrier(list, pending, barriers);
	cmd.CopyResource(list, readback.handle, scratch[plan.output]);
	finish();

	const resources = startup.move();
	let previousRows = 0;
	return {
		device: gpu.name,
		forward(ids, count) {
			if (resources.disposed) throw new Error("D3D12 encoder closed");
			if (!Number.isInteger(count) || count < 1 || count > plan.maxRows || count > ids.length) {
				throw new RangeError(`Invalid D3D12 row count: ${count}`);
			}
			for (let i = 0; i < count; i++) words[argWords + i] = ids[i];
			if (count !== previousRows) {
				for (let i = 0; i < plan.passes.length; i++) {
					const start = i * STRIDE;
					words[start] = count;
					words[start + CONSTANTS + 1] = groupsY(plan.passes[i].kernel, count);
				}
				previousRows = count;
			}
			submit();
			return output;
		},
		close() {
			resources.dispose();
		},
	};
}
