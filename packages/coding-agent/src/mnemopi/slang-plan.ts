import type { SlangWeights } from "./slang-weights";

export const kernels = ["lookup", "normalizeRows", "dense", "attention", "pool"] as const;
export type Kernel = (typeof kernels)[number];

export interface Pass {
	kernel: Kernel;
	groupsX: number;
	groupsZ: number;
	bindings: readonly (readonly [binding: number, buffer: number])[];
	uniforms: Uint32Array;
}

export interface SlangPlan {
	width: number;
	maxRows: number;
	vocab: number;
	buffers: readonly number[];
	inputs: number;
	output: number;
	passes: readonly Pass[];
}

export interface SlangRunner {
	readonly device: string;
	forward(ids: Uint32Array, count: number): Float32Array | Promise<Float32Array>;
	close(): void;
}

export function groupsY(kernel: Kernel, count: number): number {
	if (kernel === "pool") return 1;
	return kernel === "dense" ? Math.ceil(count / 16) : count;
}

export function planEncoder(weights: SlangWeights, pooling: "cls" | "mean"): SlangPlan {
	const { width, intermediate, heads, layers, vocab, maxRows, tensors } = weights;
	const buffers = tensors.map(tensor => tensor.byteLength);
	const rowBytes = maxRows * 4;
	const inputs = buffers.push(rowBytes) - 1;
	const hidden = buffers.push(rowBytes * width) - 1;
	const context = buffers.push(rowBytes * width) - 1;
	const projected = buffers.push(rowBytes * width) - 1;
	// QKV and the feed-forward activation never overlap.
	const wide = buffers.push(rowBytes * Math.max(3 * width, intermediate)) - 1;
	const output = buffers.push(width * 4) - 1;
	const passes: Pass[] = [];
	function pass(kernel: Kernel, bindings: Pass["bindings"], groupsX = 1, groupsZ = 1): Uint32Array {
		// Word zero is the live row count, set by the runner at dispatch.
		const uniforms = new Uint32Array(12);
		uniforms[1] = width;
		passes.push({ kernel, bindings, groupsX, groupsZ, uniforms });
		return uniforms;
	}

	// Consume weight/bias pairs in the packing order after the three lookup tables.
	let tensor = 3;
	const epsilon = new Float32Array(1);
	epsilon[0] = weights.epsilon;
	const epsilonBits = new Uint32Array(epsilon.buffer)[0];
	function normalize(src: number, dst: number, residual?: number): void {
		const uniforms = pass("normalizeRows", [
			[1, src],
			[2, dst],
			[7, residual ?? src],
			[8, tensor++],
			[9, tensor++],
		]);
		uniforms[3] = Number(residual !== undefined);
		uniforms[4] = epsilonBits;
	}
	function linear(src: number, dst: number, inner: number, columns: number, activation = 0): void {
		const uniforms = pass(
			"dense",
			[
				[1, src],
				[2, dst],
				[10, tensor++],
				[11, tensor++],
			],
			Math.ceil(columns / 16),
		);
		uniforms[1] = inner;
		uniforms[5] = columns;
		uniforms[6] = activation;
	}

	const lookup = pass(
		"lookup",
		[
			[2, context],
			[3, inputs],
			[4, 0],
			[5, 1],
			[6, 2],
		],
		Math.ceil(width / 128),
	);
	lookup[2] = weights.positionOffset;
	normalize(context, hidden);
	for (let layer = 0; layer < layers; layer++) {
		linear(hidden, wide, width, 3 * width);
		const attention = pass(
			"attention",
			[
				[1, wide],
				[2, context],
			],
			1,
			heads,
		);
		attention[7] = width / heads;
		linear(context, projected, width, width);
		normalize(projected, context, hidden);
		linear(context, wide, width, intermediate, weights.activation);
		linear(wide, projected, intermediate, width);
		normalize(projected, hidden, context);
	}
	const pool = pass("pool", [
		[1, hidden],
		[2, output],
	]);
	pool[8] = Number(pooling === "mean");
	return { width, maxRows, vocab, buffers, inputs, output, passes };
}
