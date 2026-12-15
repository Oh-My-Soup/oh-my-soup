import * as os from "node:os";
import * as path from "node:path";
import { $ } from "bun";
import { $which } from "../which";

type WindowsArch = "x64" | "arm64";

/** Prepare a child environment for MSVC, BoringSSL and bindgen without requiring a developer prompt. */
export async function windowsBuildEnv(
	arch: WindowsArch = process.arch === "arm64" ? "arm64" : "x64",
): Promise<NodeJS.ProcessEnv> {
	// A plain object (unlike process.env) can contain both Path and PATH on Windows.
	const { Path, ...env } = process.env;
	const paths = new Set((env.PATH ?? Path ?? "").split(path.delimiter).filter(Boolean));
	// btls-sys selects /MT when Rust links the CRT statically.
	env.RUSTFLAGS ??= "-C target-feature=+crt-static";
	env.CMAKE_GENERATOR ??= "Ninja";

	const needCmake = !$which("cmake");
	const needNinja = env.CMAKE_GENERATOR.startsWith("Ninja") && !$which("ninja");
	if (!env.INCLUDE || needCmake || needNinja) {
		const root = await visualStudioRoot(arch);
		if (!env.INCLUDE) {
			// Cargo finds MSVC itself, but libclang needs the SDK headers too.
			if (!root) throw new Error("Install Visual Studio C++ Build Tools with the Windows SDK.");
			const devCmd = path.join(root, "Common7", "Tools", "VsDevCmd.bat");
			const setup = Bun.spawnSync(
				["cmd.exe", "/d", "/s", "/c", `call "${devCmd}" -no_logo -arch=${arch} >nul && set INCLUDE && set PATH`],
				{ windowsVerbatimArguments: true, stderr: "inherit" },
			);
			const output = setup.stdout.toString();
			const include = /^INCLUDE=(.+)$/im.exec(output)?.[1];
			const devPath = /^PATH=(.+)$/im.exec(output)?.[1];
			if (setup.exitCode !== 0 || !include || !devPath) {
				throw new Error(`Failed to initialize ${devCmd} for ${arch}`);
			}
			env.INCLUDE = include;
			// VsDevCmd returns the inherited PATH too. Keep caller tools first.
			for (const dir of devPath.split(path.delimiter)) {
				if (dir) paths.add(dir);
			}
		}
		if (root && (needCmake || needNinja)) {
			const cmake = path.join(root, "Common7", "IDE", "CommonExtensions", "Microsoft", "CMake");
			if (needCmake) paths.add(path.join(cmake, "CMake", "bin"));
			if (needNinja) paths.add(path.join(cmake, "Ninja"));
		}
	}

	const programFiles = process.env.ProgramFiles ?? "C:\\Program Files";
	if (!env.LIBCLANG_PATH) {
		const clang = $which("clang");
		const llvm = path.join(programFiles, "LLVM", "bin");
		for (const dir of clang ? [path.dirname(clang), llvm] : [llvm]) {
			if (!(await Bun.file(path.join(dir, "libclang.dll")).exists())) continue;
			env.LIBCLANG_PATH = dir;
			paths.add(dir);
			break;
		}
	}
	if (arch === "x64") {
		const local = process.env.LOCALAPPDATA ?? path.join(os.homedir(), "AppData", "Local");
		paths.add(path.join(programFiles, "NASM"));
		paths.add(path.join(local, "Programs", "NASM"));
	}
	env.PATH = [...paths].join(path.delimiter);
	if (arch === "x64" && !$which("nasm", { PATH: env.PATH })) {
		throw new Error("Install NASM and add it to PATH to build BoringSSL for Windows x64.");
	}
	return env;
}

async function visualStudioRoot(arch: WindowsArch): Promise<string | undefined> {
	const vswhere = path.join(
		process.env["ProgramFiles(x86)"] ?? "C:\\Program Files (x86)",
		"Microsoft Visual Studio",
		"Installer",
		"vswhere.exe",
	);
	if (!(await Bun.file(vswhere).exists())) return undefined;
	const component =
		arch === "arm64"
			? "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
			: "Microsoft.VisualStudio.Component.VC.Tools.x86.x64";
	const vsRoot = (
		await $`${vswhere} -latest -products ${"*"} -requires ${component} -property installationPath`.text()
	).trim();
	return vsRoot || undefined;
}
