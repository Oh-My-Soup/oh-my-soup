import { errorMessage } from "../subprocess/worker-runtime";
import { GpuEngine } from "./engine";
import type { GpuInbound, GpuOutbound } from "./protocol";

interface GpuTransport {
	send(message: GpuOutbound): void;
	onMessage(handler: (message: GpuInbound) => void): () => void;
}

export function startGpuWorker(transport: GpuTransport): void {
	const engine = new GpuEngine();
	const unsubscribe = transport.onMessage(message => {
		const { id } = message;
		try {
			if (message.type === "warm") {
				transport.send({ type: "ready", id, status: engine.warm() });
			} else {
				const result = engine.compute(message.job);
				transport.send({ type: "result", id, result, status: engine.status() });
			}
		} catch (error) {
			transport.send({ type: "error", id, error: errorMessage(error), status: engine.status() });
		}
	});
	process.once("disconnect", () => {
		unsubscribe();
		engine.close();
	});
}
