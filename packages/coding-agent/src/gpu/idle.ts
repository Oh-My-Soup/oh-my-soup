import { GPU_IDLE_MS } from "./protocol";

// Shared daemons take this value at launch. Process-owned timers also follow live changes.
export let gpuIdleMs = GPU_IDLE_MS;
const waiting = new Set<GpuIdleTimer>();

export function configureGpuIdle(ms: number): void {
	if (gpuIdleMs === ms) return;
	gpuIdleMs = ms;
	for (const timer of waiting) timer.reschedule();
}

/** Only idle workers are subscribed. Settings changes count time already spent idle. */
export class GpuIdleTimer {
	#timer?: Timer;
	#since = 0;
	#expire?: () => void;

	arm(expire: () => void, overrideMs?: number): void {
		this.clear();
		this.#expire = expire;
		this.#since = performance.now();
		if (overrideMs === undefined) waiting.add(this);
		this.#schedule(overrideMs ?? gpuIdleMs);
	}

	reschedule(): void {
		clearTimeout(this.#timer);
		this.#schedule(Math.max(1, gpuIdleMs - (performance.now() - this.#since)));
	}

	#schedule(ms: number): void {
		this.#timer = setTimeout(() => {
			const expire = this.#expire;
			this.clear();
			expire?.();
		}, ms);
		this.#timer.unref();
	}

	clear(): void {
		clearTimeout(this.#timer);
		this.#timer = undefined;
		this.#expire = undefined;
		waiting.delete(this);
	}
}
