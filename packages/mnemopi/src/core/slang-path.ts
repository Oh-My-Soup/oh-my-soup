import * as fs from "node:fs";
import * as path from "node:path";
import { $which } from "@oh-my-soup/pi-utils/which";

/** Resolve the SDK's compiler library without executing slangc or searching the working directory. */
export function slangLibraryPath(): string | undefined {
	let root = process.env.SLANG_DIR;
	if (root) {
		root = path.resolve(root);
	} else {
		const compiler = $which("slangc", { requireAbsolutePaths: true });
		if (!compiler) return undefined;
		root = path.dirname(path.dirname(compiler));
	}
	const ext = process.platform === "darwin" ? "dylib" : "so";
	const paths =
		process.platform === "win32"
			? ["bin/slang-compiler.dll", "bin/slang.dll"]
			: [
					`lib/libslang-compiler.${ext}`,
					`lib/libslang.${ext}`,
					`lib64/libslang-compiler.${ext}`,
					`lib64/libslang.${ext}`,
				];
	for (const relative of paths) {
		const library = path.join(root, relative);
		if (fs.existsSync(library)) return library;
	}
	return undefined;
}
