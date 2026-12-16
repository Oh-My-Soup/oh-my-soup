import { compileExpression } from "./expression";
import { assertFinite, cpuMath, validateJob } from "./math";
import type { GpuJob, GpuResult, GpuStatus } from "./protocol";
import { ComputeDevice } from "./vulkan";

type Device = Pick<ComputeDevice, "name" | "run" | "close">;

export class GpuEngine {
	readonly #createDevice: () => Device;
	#device?: Device;
	#failure?: string;

	constructor(createDevice: () => Device = () => new ComputeDevice()) {
		this.#createDevice = createDevice;
	}

	status(): GpuStatus {
		if (this.#device) return { backend: "vulkan", device: this.#device.name };
		if (this.#failure) return { backend: "cpu", reason: this.#failure };
		return { backend: "cold" };
	}

	warm(): GpuStatus {
		this.#open();
		return this.status();
	}

	#open(): Device | undefined {
		if (!this.#device) {
			try {
				this.#device = this.#createDevice();
				this.#failure = undefined;
			} catch {
				// Compiler and driver diagnostics may contain source text or local paths.
				this.#failure = "Vulkan initialization failed";
			}
		}
		return this.#device;
	}

	compute(job: GpuJob): GpuResult {
		const length = validateJob(job);
		const expression = job.op === "kernel" ? compileExpression(job.expression!) : undefined;
		if (job.device !== "cpu") {
			// Don't repeatedly probe an unavailable driver. Explicit warm/vulkan can retry before idle exit.
			const device = this.#failure && job.device !== "vulkan" ? undefined : this.#open();
			if (device) {
				const result = this.#dispatch(device, job, length, expression?.slang);
				if (result) return result;
			}
			if (job.device === "vulkan") throw new Error(this.#failure);
		}
		// Both CPU paths check for non-finite f32 outputs before returning.
		return { device: "cpu", values: expression ? expression.run(job.a, job.b) : cpuMath(job, length) };
	}

	#dispatch(device: Device, job: GpuJob, length: number, slang?: string): GpuResult | undefined {
		let values: Float32Array;
		try {
			values = device.run(job, slang);
			if (!(values instanceof Float32Array) || values.length !== length)
				throw new Error("Invalid Vulkan output shape");
		} catch {
			this.close();
			this.#failure ??= "Vulkan execution failed";
			return undefined;
		}
		// Arithmetic errors are job errors, not a reason to discard the device or silently change precision.
		assertFinite(values, "Output");
		return { device: device.name, values };
	}

	close(): void {
		const device = this.#device;
		this.#device = undefined;
		this.#failure = undefined;
		try {
			device?.close();
		} catch {
			this.#failure = "Vulkan cleanup failed";
		}
	}
}
