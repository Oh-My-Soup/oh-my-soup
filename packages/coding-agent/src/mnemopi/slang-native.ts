import * as path from "node:path";
import type { SlangBackend } from "@oh-my-soup/pi-mnemopi/core/slang-encoder";
import { openVulkan } from "@oh-my-soup/pi-mnemopi/core/slang-vulkan";
import { $which } from "@oh-my-soup/pi-utils/which";
import { openCuda } from "./slang-cuda";
import { openDx12 } from "./slang-dx12";
import { openWebGpu } from "./slang-webgpu";

// An NVIDIA display driver alone doesn't install the toolkit Slang uses to compile PTX.
// openCuda still checks device visibility and can decline an incompatible installation.
function cudaInstalled(): boolean {
	const visible = process.env.CUDA_VISIBLE_DEVICES?.trim();
	if (visible === "" || visible === "-1") return false;
	if ($which("nvcc", { requireAbsolutePaths: true })) return true;
	const windows = process.platform === "win32";
	const runtime = new Bun.Glob(windows ? "nvrtc64_*.dll" : "libnvrtc.so*");
	const dirs = windows ? ["bin/x64", "bin"] : ["lib64", "lib"];
	for (const root of [
		process.env.CUDA_PATH,
		process.env.CUDA_HOME,
		process.platform === "linux" && "/usr/local/cuda",
	]) {
		if (!root || !path.isAbsolute(root)) continue;
		for (const dir of dirs) {
			try {
				if (!runtime.scanSync({ cwd: path.join(root, dir) }).next().done) return true;
			} catch {
				// Missing or unreadable toolkit directories must not prevent Vulkan startup.
			}
		}
	}
	return false;
}

const cuda = { name: "CUDA", open: openCuda };
const vulkan = { name: "Vulkan", open: openVulkan };
const dx12 = { name: "DX12", open: openDx12 };
const webGpu = { name: "WebGPU", open: openWebGpu };

export function selectBackends(): readonly SlangBackend[] {
	if (process.env.MNEMOPI_EMBEDDING_BACKEND === "dx12") {
		if (process.platform !== "win32") throw new Error("Slang DX12 requires Windows");
		return [dx12];
	}
	if (process.platform !== "win32" && process.platform !== "linux") return [webGpu];
	const order = process.platform === "win32" ? [vulkan, dx12, webGpu] : [vulkan, webGpu];
	if (cudaInstalled()) order.unshift(cuda);
	return order;
}
