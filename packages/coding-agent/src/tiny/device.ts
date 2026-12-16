import { $env } from "@oh-my-soup/pi-utils";

/** Auto tries Vulkan first and falls back to CPU. Explicit Vulkan requires a GPU. */
export type TinyNativeDevice = "auto" | "cpu" | "vulkan";

/** `PI_TINY_DEVICE` value selecting the mlx-lm Python backend (Apple silicon). */
export const MLX_DEVICE = "mlx";
export type TinyModelDevice = TinyNativeDevice | typeof MLX_DEVICE;

export interface TinyModelDevicePreference {
	device: TinyModelDevice;
	raw: string | undefined;
}

const DEVICE_VALUES = ["auto", "vulkan", "cpu", MLX_DEVICE] as const satisfies readonly TinyModelDevice[];

/** Whether the mlx-lm backend can run here: MLX ships Metal wheels for Apple silicon only. */
export function tinyMlxSupported(platform = process.platform, arch = process.arch): boolean {
	return platform === "darwin" && arch === "arm64";
}

export function normalizeTinyModelDevice(value: string | undefined): TinyModelDevice | undefined {
	const raw = value?.trim().toLowerCase();
	if (!raw) return undefined;
	const device = DEVICE_VALUES.find(candidate => candidate === raw);
	if (device) return device;
	throw new Error(`Unsupported PI_TINY_DEVICE=${JSON.stringify(value)}. Use ${DEVICE_VALUES.join(", ")}.`);
}

export function resolveTinyModelDevicePreference(
	value: string | undefined = $env.PI_TINY_DEVICE,
): TinyModelDevicePreference {
	return {
		device: normalizeTinyModelDevice(value) ?? "auto",
		raw: value,
	};
}

/** Sentinel for the built-in GPU-first policy, without a worker environment override. */
export const TINY_MODEL_DEVICE_DEFAULT = "default";

/** Accepted values for the `providers.tinyModelDevice` setting (validation + UI). */
export const TINY_MODEL_DEVICE_SETTING_VALUES = [TINY_MODEL_DEVICE_DEFAULT, ...DEVICE_VALUES] as const;

/** Submenu metadata for the `providers.tinyModelDevice` setting. */
export const TINY_MODEL_DEVICE_SETTING_OPTIONS = [
	{ value: TINY_MODEL_DEVICE_DEFAULT, label: "Default", description: "Try Vulkan, then fall back to CPU" },
	{ value: "auto", label: "Auto", description: "Try Vulkan, then fall back to CPU" },
	{ value: "vulkan", label: "Vulkan", description: "Require GPU acceleration with Slang and Vulkan" },
	{ value: "cpu", label: "CPU", description: "CPU-only inference" },
	{ value: MLX_DEVICE, label: "MLX", description: "Apple silicon GPU via mlx-lm (Python subprocess; macOS arm64)" },
] as const satisfies ReadonlyArray<{
	value: (typeof TINY_MODEL_DEVICE_SETTING_VALUES)[number];
	label: string;
	description: string;
}>;

/** Omit the override for the default setting. Workers validate explicit devices at startup. */
export function tinyModelDeviceSettingToEnv(value: string | undefined): string | undefined {
	if (!value || value === TINY_MODEL_DEVICE_DEFAULT) return undefined;
	return value;
}
