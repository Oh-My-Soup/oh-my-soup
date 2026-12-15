import * as path from "node:path";
import { $ } from "bun";
import { $which } from "../which";

/** Keep user tools first, then look for CMake and Ninja bundled with Visual Studio outside a developer prompt. */
export async function windowsCmakePath(): Promise<string> {
	const current = process.env.PATH ?? "";
	if ($which("cmake") && $which("ninja")) return current;
	const vsRoot = await visualStudioRoot();
	if (!vsRoot) return current;
	const cmake = path.join(vsRoot, "Common7", "IDE", "CommonExtensions", "Microsoft", "CMake");
	return [current, path.join(cmake, "CMake", "bin"), path.join(cmake, "Ninja")].filter(Boolean).join(path.delimiter);
}

/** Locate the Visual Studio installation providing the host C++ build tools. */
export async function visualStudioRoot(): Promise<string | undefined> {
	const vswhere = path.join(
		process.env["ProgramFiles(x86)"] ?? "C:\\Program Files (x86)",
		"Microsoft Visual Studio",
		"Installer",
		"vswhere.exe",
	);
	if (!(await Bun.file(vswhere).exists())) return undefined;
	const component =
		process.arch === "arm64"
			? "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
			: "Microsoft.VisualStudio.Component.VC.Tools.x86.x64";
	const vsRoot = (
		await $`${vswhere} -latest -products ${"*"} -requires ${component} -property installationPath`.text()
	).trim();
	return vsRoot || undefined;
}
