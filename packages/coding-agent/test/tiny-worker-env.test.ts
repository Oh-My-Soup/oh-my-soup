import { describe, expect, it, test } from "bun:test";
import * as path from "node:path";
import { ipcEndpoint } from "@oh-my-soup/pi-natives";
import { sharedWorkerLogPath } from "@oh-my-soup/pi-coding-agent/subprocess/shared-worker";
import { nativeLibraryPathOverlay, workerEnvFromParent } from "@oh-my-soup/pi-coding-agent/subprocess/worker-client";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { cfgProvidersTinyModelDevice } from "@oh-my-soup/pi-coding-agent/session/settings";
import { tinyWorkerEnvOverlay } from "@oh-my-soup/pi-coding-agent/tiny/title-client";
import { tinyWorkerName } from "@oh-my-soup/pi-coding-agent/tiny/title-protocol";

describe("workerEnvFromParent", () => {
	it("drops inherited git repo-location overrides but keeps an explicit overlay", () => {
		// Managed PTY daemons spawn from this snapshot; an inherited GIT_DIR targets the wrong worktree (#11082).
		const previous = process.env.GIT_DIR;
		process.env.GIT_DIR = "/primary/.git";
		try {
			const env = workerEnvFromParent({ GIT_WORK_TREE: "/secondary", OMS_WORKER_ENV_PROBE: "kept" });
			expect(env.GIT_DIR).toBeUndefined();
			expect(env.GIT_WORK_TREE).toBe("/secondary");
			expect(env.OMS_WORKER_ENV_PROBE).toBe("kept");
		} finally {
			if (previous === undefined) delete process.env.GIT_DIR;
			else process.env.GIT_DIR = previous;
		}
	});
});

test.each([
	["vulkan", "fp16", { PI_TINY_DEVICE: "vulkan", PI_TINY_DTYPE: "fp16" }],
	["default", "default", {}],
	[undefined, undefined, {}],
])("tinyWorkerEnvOverlay(%p, %p) maps only non-default settings", (device, dtype, expected) => {
	expect(tinyWorkerEnvOverlay(device, dtype)).toEqual(expected);
});

describe("PI_TINY_DEVICE", () => {
	it("wins over the persisted setting case-insensitively and ignores unknown devices", () => {
		const previous = process.env.PI_TINY_DEVICE;
		const settings = Settings.isolated();
		cfgProvidersTinyModelDevice.set(settings, "vulkan");
		try {
			process.env.PI_TINY_DEVICE = "CPU";
			expect(cfgProvidersTinyModelDevice.get(settings)).toBe("cpu");
			process.env.PI_TINY_DEVICE = "quantum";
			expect(cfgProvidersTinyModelDevice.get(settings)).toBe("vulkan");
		} finally {
			if (previous === undefined) delete process.env.PI_TINY_DEVICE;
			else process.env.PI_TINY_DEVICE = previous;
		}
	});
});

test.each<[string, Record<string, string>, NodeJS.Platform, Record<string, string>]>([
	[
		"appends advertised dirs after an inherited LD_LIBRARY_PATH",
		{ LD_LIBRARY_PATH: "/inherited", OMS_NATIVE_LIBRARY_PATH: "/store/gcc/lib" },
		"linux",
		{ LD_LIBRARY_PATH: "/inherited:/store/gcc/lib" },
	],
	[
		"uses the advertised dirs alone when nothing is inherited",
		{ OMS_NATIVE_LIBRARY_PATH: "/store/gcc/lib:/store/libgcc/lib" },
		"linux",
		{ LD_LIBRARY_PATH: "/store/gcc/lib:/store/libgcc/lib" },
	],
	["stays out of the env on darwin", { OMS_NATIVE_LIBRARY_PATH: "/store/gcc/lib" }, "darwin", {}],
	["stays out of the env on win32", { OMS_NATIVE_LIBRARY_PATH: "/store/gcc/lib" }, "win32", {}],
	["stays out when no dirs are advertised", { LD_LIBRARY_PATH: "/inherited" }, "linux", {}],
	["stays out when the advertised dirs are empty", { OMS_NATIVE_LIBRARY_PATH: "" }, "linux", {}],
])("nativeLibraryPathOverlay %s", (_label, env, platform, expected) => {
	expect(nativeLibraryPathOverlay(env, platform)).toEqual(expected);
});

describe("sharedWorkerLogPath", () => {
	// Regression: the log used to be `${endpoint}.log`, which on Windows turns
	// the named-pipe endpoint (`\\.\pipe\oms-tiny-…`) into an unopenable file
	// path and crashed `--smoke-test` with ENOENT.
	it("stays under the runtime directory instead of deriving from the endpoint", () => {
		const runtimeDir = "/runtime";
		const name = tinyWorkerName("lfm2.5-230m", "native");
		const logPath = sharedWorkerLogPath(runtimeDir, name);
		// `path.join` is platform-native, so assert containment through
		// `path.relative` rather than assuming the host's separator: on Windows
		// the same call yields `\runtime\<name>.log`.
		const relativeToRuntime = path.relative(runtimeDir, logPath);
		expect(path.isAbsolute(relativeToRuntime)).toBe(false);
		expect(relativeToRuntime.startsWith("..")).toBe(false);
		expect(logPath.endsWith(".log")).toBe(true);
		expect(logPath.includes(".sock")).toBe(false);
		if (process.platform === "win32") {
			expect(ipcEndpoint(runtimeDir, name).startsWith("\\\\.\\pipe\\")).toBe(true);
			expect(logPath.startsWith("\\\\.\\pipe\\")).toBe(false);
		}
	});
});
