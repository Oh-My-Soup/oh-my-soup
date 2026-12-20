/**
 * Verifies `compile-binary.ts` target classification and AOT opt-in default:
 * AOT is disabled by default (requires explicit `aot: true`), while
 * `isNativeCompileTarget` still identifies matching host targets when opting in.
 */
import { describe, expect, test } from "bun:test";
import { type CompileHostInfo, isNativeCompileTarget, resolveAotEnabled } from "../scripts/compile-binary";

const linuxX64Glibc: CompileHostInfo = { platform: "linux", arch: "x64", musl: false };
const linuxArm64Glibc: CompileHostInfo = { platform: "linux", arch: "arm64", musl: false };
const linuxX64Musl: CompileHostInfo = { platform: "linux", arch: "x64", musl: true };
const linuxArm64Musl: CompileHostInfo = { platform: "linux", arch: "arm64", musl: true };
const darwinArm64: CompileHostInfo = { platform: "darwin", arch: "arm64", musl: false };
const win32X64: CompileHostInfo = { platform: "win32", arch: "x64", musl: false };

describe("resolveAotEnabled", () => {
	test("defaults to false unless explicitly opted in", () => {
		expect(resolveAotEnabled({})).toBe(false);
		expect(resolveAotEnabled({ aot: false })).toBe(false);
		expect(resolveAotEnabled({ aot: true })).toBe(true);
	});
});

describe("isNativeCompileTarget", () => {
	test.each<[string, Bun.Build.CompileTarget | undefined, CompileHostInfo, boolean]>([
		["omitted target builds natively on any host", undefined, linuxArm64Glibc, true],
		["linux-x64 baseline matches linux-x64 glibc host", "bun-linux-x64-baseline", linuxX64Glibc, true],
		["linux-arm64 matches linux-arm64 glibc host", "bun-linux-arm64", linuxArm64Glibc, true],
		["linux-arm64 is cross on linux-x64 host", "bun-linux-arm64", linuxX64Glibc, false],
		["linux-x64 is cross on linux-arm64 host", "bun-linux-x64-baseline", linuxArm64Glibc, false],
		["linux-musl-x64 is cross on linux-x64 glibc host", "bun-linux-x64-baseline-musl", linuxX64Glibc, false],
		["linux-musl-x64 matches linux-x64 musl host", "bun-linux-x64-baseline-musl", linuxX64Musl, true],
		["linux-musl-arm64 matches linux-arm64 musl host", "bun-linux-arm64-musl", linuxArm64Musl, true],
		["linux-arm64 glibc is cross on linux-arm64 musl host", "bun-linux-arm64", linuxArm64Musl, false],
		["darwin-arm64 matches darwin-arm64 host", "bun-darwin-arm64", darwinArm64, true],
		["darwin-x64 is cross on darwin-arm64 host", "bun-darwin-x64", darwinArm64, false],
		["windows-x64 baseline stays explicit on windows-x64 host", "bun-windows-x64-baseline", win32X64, false],
		["windows-x64 default matches windows-x64 host", "bun-windows-x64", win32X64, true],
		["windows-x64 is cross on linux-x64 host", "bun-windows-x64-baseline", linuxX64Glibc, false],
	])("%s", (_label, target, host, expected) => {
		expect(isNativeCompileTarget(target, host)).toBe(expected);
	});
});
