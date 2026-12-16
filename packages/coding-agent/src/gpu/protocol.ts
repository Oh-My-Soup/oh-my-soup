export const GPU_WORKER_ARG = "__oms_worker_gpu_compute";
export const GPU_IDLE_MS = 15 * 60_000;
export const MAX_VALUES = 1_048_576;
export const MAX_MACS = 268_435_456;

export type GpuOperation =
	| "add"
	| "sub"
	| "mul"
	| "div"
	| "dot"
	| "sum"
	| "mean"
	| "min"
	| "max"
	| "matmul"
	| "cosine"
	| "distance"
	| "kernel";
export interface GpuJob {
	op: GpuOperation;
	a: Float32Array;
	b?: Float32Array;
	rows?: number;
	inner?: number;
	cols?: number;
	expression?: string;
	device?: "auto" | "cpu" | "vulkan";
}
export interface GpuStatus {
	backend: "cold" | "cpu" | "vulkan";
	device?: string;
	reason?: string;
}
export interface GpuResult {
	device: string;
	values: Float32Array;
}
export type GpuInbound = { type: "warm"; id: string } | { type: "compute"; id: string; job: GpuJob };
export type GpuOutbound =
	| { type: "ready"; id: string; status: GpuStatus }
	| { type: "result"; id: string; result: GpuResult; status: GpuStatus }
	| { type: "error"; id: string; error: string; status: GpuStatus };
