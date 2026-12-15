#!/usr/bin/env bun
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { parseArgs } from "node:util";
import { visualStudioRoot } from "@oh-my-soup/pi-utils/build/windows";
import { $which } from "@oh-my-soup/pi-utils/which";

export interface AgyTransportBuildOptions {
	out?: string;
	platform?: string;
	arch?: string;
	runtimeTarget?: Bun.Build.CompileTarget;
}

/** Build the Rust helper for a source install or a standalone-binary target. */
export async function buildAgyTransport(options: AgyTransportBuildOptions = {}): Promise<string> {
	const platform = options.platform ?? process.platform;
	const arch = options.arch ?? process.arch;
	const cpu =
		arch === "x64" || arch === "x86_64" ? "x86_64" : arch === "arm64" || arch === "aarch64" ? "aarch64" : null;
	const musl = options.runtimeTarget?.includes("-musl") ?? false;
	const targetOs =
		platform === "win32" || platform === "windows"
			? "windows"
			: platform === "darwin"
				? "apple-darwin"
				: platform === "linux"
					? `unknown-linux-${musl ? "musl" : "gnu"}`
					: null;
	if (!cpu || !targetOs) throw new Error(`Unsupported Antigravity transport target: ${platform}-${arch}`);
	const triple = targetOs === "windows" ? `${cpu}-pc-windows-msvc` : `${cpu}-${targetOs}`;
	const filename = `agy-transport${targetOs === "windows" ? ".exe" : ""}`;
	const executable = path.resolve(options.out ?? path.join(import.meta.dir, "../dist", filename));
	const manifest = path.resolve(import.meta.dir, "../src/providers/agy-transport-rs/Cargo.toml");
	// CMake caches absolute source paths and generators. Sharing one Cargo target
	// dir across worktrees or installed SDK copies can reuse an incompatible cache.
	const cacheKey = `oms-agy-transport-${Bun.SHA256.hash(manifest, "hex").slice(0, 16)}`;
	await fs.mkdir(path.dirname(executable), { recursive: true });
	const prebuilt = process.env.OMS_AGY_TRANSPORT_BINARY;
	if (prebuilt) {
		if (process.env.OMS_AGY_TRANSPORT_TRIPLE !== triple || !path.isAbsolute(prebuilt)) {
			throw new Error(
				`Expected an absolute Antigravity helper for ${triple} (OMS_AGY_TRANSPORT_BINARY and OMS_AGY_TRANSPORT_TRIPLE)`,
			);
		}
		await fs.copyFile(prebuilt, executable);
		return executable;
	}
	const targetDir = process.env.CARGO_TARGET_DIR ?? path.join(os.homedir(), ".cache", cacheKey);
	const env: NodeJS.ProcessEnv = { ...process.env, CARGO_TARGET_DIR: targetDir };
	if (process.platform === "win32" && targetOs === "windows") {
		// Match the release MSVC build: btls-sys selects /MT when Rust links the CRT statically.
		env.RUSTFLAGS ??= "-C target-feature=+crt-static";
		env.CMAKE_GENERATOR ??= "Ninja";
		// Cargo finds MSVC itself, but libclang also needs the SDK headers from the developer prompt.
		if (!env.INCLUDE) {
			const root = await visualStudioRoot();
			if (!root) throw new Error("Install Visual Studio C++ Build Tools with the Windows SDK.");
			const devCmd = path.join(root, "Common7", "Tools", "VsDevCmd.bat");
			const arch = cpu === "x86_64" ? "x64" : "arm64";
			const setup = Bun.spawnSync(
				["cmd.exe", "/d", "/s", "/c", `call "${devCmd}" -no_logo -arch=${arch} >nul && set INCLUDE && set PATH`],
				{ windowsVerbatimArguments: true, stderr: "inherit" },
			);
			if (setup.exitCode !== 0) throw new Error(`Failed to initialize ${devCmd} for ${arch}`);
			for (const line of setup.stdout.toString().split(/\r?\n/)) {
				const match = /^(INCLUDE|PATH)=(.*)$/i.exec(line);
				if (match) env[match[1].toUpperCase()] = match[2];
			}
		}
		const programFiles = process.env.ProgramFiles ?? "C:\\Program Files";
		const local = process.env.LOCALAPPDATA ?? path.join(os.homedir(), "AppData", "Local");
		env.PATH = [
			env.PATH,
			path.join(programFiles, "LLVM", "bin"),
			path.join(programFiles, "NASM"),
			path.join(local, "Programs", "NASM"),
		].join(path.delimiter);
		if (cpu === "x86_64" && !$which("nasm", { PATH: env.PATH })) {
			throw new Error("Install NASM and add it to PATH to build the Windows x64 Antigravity transport.");
		}
	}
	const command = ["cargo", "build", "--locked", "--release", "--target", triple, "--manifest-path", manifest];
	const proc = Bun.spawn(command, { env, stdout: "inherit", stderr: "inherit" });
	if ((await proc.exited) !== 0) throw new Error(`Antigravity transport build failed: ${triple}`);
	await fs.copyFile(path.join(targetDir, triple, "release", filename), executable);
	return executable;
}

if (import.meta.main) {
	const { values } = parseArgs({ options: { out: { type: "string" } } });
	console.log(await buildAgyTransport({ out: values.out }));
}
