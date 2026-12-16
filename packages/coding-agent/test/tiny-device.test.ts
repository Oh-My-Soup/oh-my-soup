import { describe, expect, it } from "bun:test";
import {
	normalizeTinyModelDevice,
	resolveTinyModelDevicePreference,
	TINY_MODEL_DEVICE_DEFAULT,
	TINY_MODEL_DEVICE_SETTING_OPTIONS,
	TINY_MODEL_DEVICE_SETTING_VALUES,
	tinyMlxSupported,
	tinyModelDeviceSettingToEnv,
} from "@oh-my-soup/pi-coding-agent/tiny/device";

describe("tiny model device selection", () => {
	it("defaults to automatic GPU selection when unset or blank", () => {
		const previous = Bun.env.PI_TINY_DEVICE;
		try {
			delete Bun.env.PI_TINY_DEVICE;
			expect(resolveTinyModelDevicePreference()).toEqual({ device: "auto", raw: undefined });
			Bun.env.PI_TINY_DEVICE = " CPU ";
			expect(resolveTinyModelDevicePreference()).toEqual({ device: "cpu", raw: " CPU " });
			expect(resolveTinyModelDevicePreference("  ")).toEqual({ device: "auto", raw: "  " });
		} finally {
			if (previous === undefined) delete Bun.env.PI_TINY_DEVICE;
			else Bun.env.PI_TINY_DEVICE = previous;
		}
	});

	it("distinguishes required Vulkan, CPU and MLX from automatic selection", () => {
		for (const device of ["auto", "vulkan", "cpu", "mlx"] as const) {
			const raw = ` ${device.toUpperCase()} `;
			expect(resolveTinyModelDevicePreference(raw)).toEqual({ device, raw });
		}
	});

	it("only offers MLX on Apple silicon", () => {
		expect(tinyMlxSupported("darwin", "arm64")).toBe(true);
		expect(tinyMlxSupported("darwin", "x64")).toBe(false);
		expect(tinyMlxSupported("linux", "arm64")).toBe(false);
	});

	it("rejects retired aliases and unsupported providers", () => {
		for (const device of ["gpu", "metal", "webgpu", "cuda", "neural-magic"]) {
			expect(() => resolveTinyModelDevicePreference(device)).toThrow("Unsupported PI_TINY_DEVICE");
		}
	});
});

describe("tiny model device setting → PI_TINY_DEVICE mapping", () => {
	it("omits the override for the default setting", () => {
		expect(tinyModelDeviceSettingToEnv(TINY_MODEL_DEVICE_DEFAULT)).toBeUndefined();
		expect(tinyModelDeviceSettingToEnv(undefined)).toBeUndefined();
		expect(tinyModelDeviceSettingToEnv("")).toBeUndefined();
	});

	it("offers only supported devices and forwards each explicit setting unchanged", () => {
		expect(TINY_MODEL_DEVICE_SETTING_VALUES).toEqual(["default", "auto", "vulkan", "cpu", "mlx"]);
		const options = TINY_MODEL_DEVICE_SETTING_OPTIONS.map(option => option.value);
		expect<readonly string[]>(options).toEqual(TINY_MODEL_DEVICE_SETTING_VALUES);
		for (const value of TINY_MODEL_DEVICE_SETTING_VALUES) {
			if (value === TINY_MODEL_DEVICE_DEFAULT) continue;
			expect(normalizeTinyModelDevice(tinyModelDeviceSettingToEnv(value))).toBe(value);
		}
	});
});
