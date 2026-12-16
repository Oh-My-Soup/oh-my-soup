import * as fs from "node:fs/promises";
import * as path from "node:path";
import { throwIfAborted } from "../tool-errors";

export const toolchains = ["rust-msvc", "rust", "node", "python", "cpp"] as const;
export type Toolchain = (typeof toolchains)[number];

interface Discovery {
	tools: Map<string, string>;
	missing: string[];
	overrides: Record<string, string>;
}

const windows = process.platform === "win32";
const arch = process.arch === "arm64" ? "arm64" : "x64";

function absolute(value: string): boolean {
	return path.isAbsolute(value) && !/^[\\/]{2}|[\p{Cc}]/u.test(value) && (!windows || /^[a-z]:[\\/]/i.test(value));
}

async function versions(root: string): Promise<string[]> {
	if (!absolute(root)) return [];
	try {
		const entries = await fs.readdir(root);
		return entries
			.filter(entry => /^\d+(?:\.\d+)*$/.test(entry))
			.sort((a, b) => b.localeCompare(a, "en", { numeric: true }))
			.slice(0, 16);
	} catch {
		return [];
	}
}

async function visualStudio(env: NodeJS.ProcessEnv, programFiles: string, x86: string): Promise<string | undefined> {
	if (env.VSINSTALLDIR && absolute(env.VSINSTALLDIR)) return env.VSINSTALLDIR;
	for (const base of [programFiles, x86]) {
		const root = path.join(base, "Microsoft Visual Studio");
		for (const year of await versions(root)) {
			for (const edition of ["Enterprise", "Professional", "Community", "BuildTools"]) {
				const dir = path.join(root, year, edition);
				if (
					await Bun.file(
						path.join(dir, "VC", "Auxiliary", "Build", "Microsoft.VCToolsVersion.default.txt"),
					).exists()
				) {
					return dir;
				}
			}
		}
	}
}

// Read installed components directly: a handle must never invoke cmd, a batch file or a shell profile.
async function windowsPaths(result: Discovery, dirs: Set<string>, env: NodeJS.ProcessEnv, signal?: AbortSignal) {
	const { overrides, missing, tools } = result;
	const pf = env.ProgramFiles ?? "C:\\Program Files";
	const x86 = env["ProgramFiles(x86)"] ?? "C:\\Program Files (x86)";
	const vs = await visualStudio(env, pf, x86);
	const vc = vs && path.join(vs, "VC", "Tools", "MSVC");
	let compiler = env.VCToolsInstallDir;
	if (!compiler && vc) {
		for (const version of await versions(vc)) {
			throwIfAborted(signal);
			const candidate = path.join(vc, version);
			if (await Bun.file(path.join(candidate, "bin", `Host${arch}`, arch, "cl.exe")).exists()) {
				compiler = candidate;
				break;
			}
		}
	}
	const includes: string[] = [];
	const libs: string[] = [];
	if (compiler && absolute(compiler)) {
		dirs.add(path.join(compiler, "bin", `Host${arch}`, arch));
		includes.push(path.join(compiler, "include"));
		libs.push(path.join(compiler, "lib", arch));
		overrides.VCToolsInstallDir = path.join(compiler, ".") + path.sep;
	} else missing.push("Visual Studio C++ Build Tools");
	const sdk = env.WindowsSdkDir ?? path.join(x86, "Windows Kits", "10");
	for (const version of await versions(path.join(sdk, "Include"))) {
		throwIfAborted(signal);
		const include = path.join(sdk, "Include", version);
		const lib = path.join(sdk, "Lib", version);
		if (
			!(await Bun.file(path.join(include, "um", "Windows.h")).exists()) ||
			!(await Bun.file(path.join(include, "ucrt", "stdio.h")).exists()) ||
			!(await Bun.file(path.join(lib, "um", arch, "kernel32.lib")).exists()) ||
			!(await Bun.file(path.join(lib, "ucrt", arch, "ucrt.lib")).exists())
		) {
			continue;
		}
		tools.set(`Windows SDK ${version}`, sdk);
		overrides.WindowsSdkDir = path.join(sdk, ".") + path.sep;
		overrides.WindowsSDKVersion = version + path.sep;
		dirs.add(path.join(sdk, "bin", version, arch));
		for (const name of ["ucrt", "shared", "um", "winrt", "cppwinrt"]) includes.push(path.join(include, name));
		libs.push(path.join(lib, "ucrt", arch), path.join(lib, "um", arch));
		break;
	}
	if (!overrides.WindowsSDKVersion) missing.push(`Windows SDK headers and libraries (${arch})`);
	if (includes.length) overrides.INCLUDE = includes.join(path.delimiter);
	if (libs.length) overrides.LIB = libs.join(path.delimiter);
	if (vs) {
		const cmake = path.join(vs, "Common7", "IDE", "CommonExtensions", "Microsoft", "CMake");
		dirs.add(path.join(cmake, "CMake", "bin"));
		dirs.add(path.join(cmake, "Ninja"));
		dirs.add(path.join(vs, "VC", "Tools", "Llvm", arch, "bin"));
	}
	if (env.LIBCLANG_PATH && absolute(env.LIBCLANG_PATH)) dirs.add(env.LIBCLANG_PATH);
	dirs.add(path.join(pf, "LLVM", "bin"));
	dirs.add(path.join(pf, "CMake", "bin"));
	dirs.add(path.join(pf, "NASM"));
	if (env.LOCALAPPDATA) dirs.add(path.join(env.LOCALAPPDATA, "Programs", "NASM"));
}

export async function discoverToolchain(
	name: Toolchain,
	signal?: AbortSignal,
	env: NodeJS.ProcessEnv = process.env,
): Promise<Discovery> {
	throwIfAborted(signal);
	const result: Discovery = { tools: new Map(), missing: [], overrides: {} };
	const { missing, tools, overrides } = result;
	if (name === "rust-msvc" && !windows) {
		missing.push("rust-msvc requires Windows; use rust on this host");
		return result;
	}
	const native = name === "rust-msvc" || name === "cpp";
	const dirs = new Set<string>();
	if (windows && native) await windowsPaths(result, dirs, env, signal);
	for (const dir of (env.PATH ?? env.Path ?? "").split(path.delimiter)) {
		if (absolute(dir) && !/\\WindowsApps\\?$/i.test(dir)) dirs.add(path.resolve(dir));
	}
	const home = env.USERPROFILE ?? env.HOME;
	if (name === "rust" || name === "rust-msvc") {
		const cargo = env.CARGO_HOME ?? (home && path.join(home, ".cargo"));
		if (cargo && absolute(cargo)) dirs.add(path.join(cargo, "bin"));
	}
	if (name === "node" && home && absolute(home)) dirs.add(path.join(home, ".bun", "bin"));
	const PATH = [...dirs].join(path.delimiter);
	function locate(command: string, required = true): boolean {
		throwIfAborted(signal);
		const executable = PATH && Bun.which(windows ? `${command}.exe` : command, { PATH });
		if (executable && dirs.has(path.dirname(executable))) {
			tools.set(command, executable);
			return true;
		}
		if (required) missing.push(command);
		return false;
	}
	if (name === "node") {
		locate("node");
		locate("bun", false);
	} else if (name === "python") {
		if (!locate("python3", false)) locate("python");
	} else if (name !== "cpp") {
		locate("rustc");
		locate("cargo");
	}
	if (native) {
		if (windows) {
			locate("cl");
			locate("link");
			locate("rc");
			for (const dir of dirs) {
				throwIfAborted(signal);
				const dll = path.join(dir, "libclang.dll");
				if (!(await Bun.file(dll).exists())) continue;
				overrides.LIBCLANG_PATH = dir;
				tools.set("libclang", dll);
				break;
			}
			if (!overrides.LIBCLANG_PATH && name === "rust-msvc") missing.push("LLVM libclang.dll");
		} else if (!locate("c++", false) && !locate("g++", false)) locate("clang++");
		locate("clang", false);
		locate("cmake", name === "rust-msvc");
		locate("ninja", name === "rust-msvc");
		locate("nasm", name === "rust-msvc" && arch === "x64");
		if (name === "rust-msvc") overrides.CMAKE_GENERATOR = "Ninja";
	}
	if (PATH) overrides.PATH = PATH;
	return result;
}
