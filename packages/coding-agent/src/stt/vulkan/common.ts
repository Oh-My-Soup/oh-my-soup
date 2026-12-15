import type { Dispatch } from "./gpu";

export const commonKernels: readonly string[] = ["loadState", "saveState", "linearPair", "linearBlock"];

/** Project token-major scratch rows. Weights are [inputs, outputs] unless stored transposed. */
export function linear(
	dispatch: Dispatch,
	src: number,
	dst: number,
	weights: number,
	rows: number,
	inputs: number,
	outputs: number,
	transpose = false,
): void {
	const pair = rows <= 2;
	dispatch(
		pair ? "linearPair" : "linearBlock",
		Math.ceil(outputs / (pair ? 16 : 32)),
		Math.ceil(rows / 32),
		1,
		src,
		dst,
		weights,
		rows,
		inputs,
		outputs,
		Number(transpose),
	);
}
