import { dlopen } from "bun:ffi";
import * as fs from "node:fs";
import * as path from "node:path";
import { isFullyQualifiedPath } from "@oh-my-soup/pi-utils/path";
import { $which } from "@oh-my-soup/pi-utils/which";

function* dxcDirectories(library: string): Generator<string> {
	yield path.dirname(library);
	const dxc = $which("dxc", { requireAbsolutePaths: true });
	if (dxc) yield path.dirname(dxc);

	const programFiles = process.env["ProgramFiles(x86)"];
	const kits = programFiles && path.join(programFiles, "Windows Kits", "10");
	for (const root of new Set([process.env.WindowsSdkDir, kits])) {
		if (!root || !isFullyQualifiedPath(root)) continue;
		const bin = path.join(root, "bin");
		if (!fs.existsSync(bin)) continue;
		const versions = fs.readdirSync(bin).filter(name => /^\d+\.\d+\.\d+\.\d+$/.test(name));
		versions.sort((a, b) => b.localeCompare(a, "en", { numeric: true }));
		for (const version of versions) yield path.join(bin, version, "x64");
	}
}

/** Slang looks up DXC by name. Hold a matching compiler and validator until Slang unloads. */
export function preloadDxc(scope: DisposableStack, library: string): void {
	if (process.platform !== "win32" || process.arch !== "x64") throw new Error("Slang DXIL requires Windows x64");
	if (!isFullyQualifiedPath(library)) throw new Error("Slang DXIL requires an absolute compiler library path");
	const kernel = dlopen("kernel32.dll", {
		LoadLibraryExW: { args: ["buffer", "ptr", "u32"], returns: "ptr" },
		FreeLibrary: { args: ["ptr"], returns: "i32" },
	});
	scope.defer(() => kernel.close());
	const { LoadLibraryExW, FreeLibrary } = kernel.symbols;
	// Restrict dependency lookup to the DLL's own directory and System32.
	const flags = 0x100 | 0x800; // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
	for (const directory of dxcDirectories(library)) {
		const compilerPath = path.join(directory, "dxcompiler.dll");
		if (!fs.existsSync(compilerPath)) continue;
		const validatorPath = path.join(directory, "dxil.dll");
		const validator = LoadLibraryExW(Buffer.from(`${validatorPath}\0`, "utf16le"), null, flags);
		if (!validator) continue;
		using pair = new DisposableStack();
		pair.defer(() => FreeLibrary(validator));
		const compiler = LoadLibraryExW(Buffer.from(`${compilerPath}\0`, "utf16le"), null, flags);
		if (!compiler) continue;
		pair.defer(() => FreeLibrary(compiler));
		scope.use(pair.move());
		return;
	}
	throw new Error(
		"Slang DXIL could not load x64 dxcompiler.dll and dxil.dll. Install the Windows SDK or place both DLLs beside Slang or dxc.exe on PATH.",
	);
}
