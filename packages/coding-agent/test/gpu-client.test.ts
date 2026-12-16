import { describe, expect, it, spyOn } from "bun:test";
import { withTimeout } from "@oh-my-soup/pi-utils";
import { GpuClient } from "../src/gpu/client";
import type { GpuJob } from "../src/gpu/protocol";
import * as workers from "../src/subprocess/worker-client";

const sum: GpuJob = { op: "sum", device: "cpu", a: new Float32Array([1, 2, 4]) };
const dot: GpuJob = { op: "dot", device: "cpu", a: sum.a, b: new Float32Array([3, 2, 1]) };
const timeout = workers.SMOKE_TEST_TIMEOUT_MS * 2;

describe("GPU compute subprocess", () => {
	it(
		"keeps a warm worker through queued work, reaps it when idle and reloads on demand",
		async () => {
			// Observe the real child exit rather than sleeping for an assumed timer or startup latency.
			const spawn = spyOn(workers, "createWorkerSubprocess");
			const client = new GpuClient(25);
			try {
				expect(client.status().backend).toBe("cold");
				expect(spawn).not.toHaveBeenCalled();
				const [warm, result] = await Promise.all([client.warm(), client.compute(dot)]);
				expect(["vulkan", "cpu"]).toContain(warm.backend);
				expect(client.status()).toEqual(warm);
				expect(result).toEqual({ device: "cpu", values: new Float32Array([11]) });
				expect(spawn).toHaveBeenCalledTimes(1);
				const first = spawn.mock.results[0];
				if (first?.type !== "return") throw new Error("Missing GPU worker process");
				await withTimeout(first.value.proc.exited, 5_000, "Idle GPU child was not reaped");
				expect(client.status().backend).toBe("cold");
				expect(spawn).toHaveBeenCalledTimes(1);
				expect((await client.compute(sum)).values).toEqual(new Float32Array([7]));
				expect(spawn).toHaveBeenCalledTimes(2);
			} finally {
				spawn.mockRestore();
				await client.terminate();
			}
		},
		timeout,
	);

	it(
		"cancels only the queued caller and preserves the active computation across a job error",
		async () => {
			const client = new GpuClient();
			const cancel = new AbortController();
			const reason = new Error("cancel waiting job");
			try {
				const first = client.compute(sum);
				const waiting = client.compute(dot, cancel.signal);
				const invalid = client.compute({ ...dot, b: new Float32Array([1]) });
				const last = client.compute(dot);
				const results = Promise.allSettled([first, waiting, invalid, last]);
				cancel.abort(reason);
				expect(await results).toEqual([
					{ status: "fulfilled", value: { device: "cpu", values: new Float32Array([7]) } },
					{ status: "rejected", reason },
					{ status: "rejected", reason: expect.any(Error) },
					{ status: "fulfilled", value: { device: "cpu", values: new Float32Array([11]) } },
				]);
			} finally {
				await client.terminate();
			}
		},
		timeout,
	);

	it(
		"interrupts the active child without dropping the next request or spawning for pre-aborted work",
		async () => {
			const spawn = spyOn(workers, "createWorkerSubprocess");
			const client = new GpuClient();
			const cancel = new AbortController();
			const reason = new Error("cancel active job");
			try {
				await expect(client.compute(sum, AbortSignal.abort(reason))).rejects.toBe(reason);
				expect(spawn).not.toHaveBeenCalled();
				const active = client.compute(sum, cancel.signal);
				const next = client.compute(dot);
				// Both requests are registered, but no IPC response can run before this turn ends.
				cancel.abort(reason);
				await expect(active).rejects.toBe(reason);
				expect((await next).values).toEqual(new Float32Array([11]));
				expect(spawn).toHaveBeenCalledTimes(2);
				const first = spawn.mock.results[0];
				if (first?.type !== "return") throw new Error("Missing cancelled GPU worker process");
				await withTimeout(first.value.proc.exited, 5_000, "Cancelled GPU child was not reaped");
			} finally {
				spawn.mockRestore();
				await client.terminate();
			}
		},
		timeout,
	);

	it(
		"rejects excess work and settles every accepted request on explicit shutdown",
		async () => {
			const client = new GpuClient();
			try {
				const pending = Promise.allSettled(Array.from({ length: 32 }, () => client.compute(sum)));
				await client.terminate();
				const results = await pending;
				const errors = results.map(result => {
					if (result.status === "fulfilled") throw new Error("Shutdown let a pending request complete");
					return result.reason;
				});
				expect(errors[0]).toHaveProperty("message", expect.stringMatching(/terminated/));
				expect(errors.at(-1)).toHaveProperty("message", expect.stringMatching(/queue is full/));
				expect((await client.compute(sum)).values).toEqual(new Float32Array([7]));
			} finally {
				await client.terminate();
			}
		},
		timeout,
	);
});
