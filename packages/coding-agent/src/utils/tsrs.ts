import * as fs from "node:fs";
import { createRequire } from "node:module";
import * as path from "node:path";
import { isExecutable } from "@oh-my-soup/pi-utils/executable";
import { $which, type WhichOptions } from "@oh-my-soup/pi-utils/which";
import { isMuslLinux } from "./platform";

const executable = process.platform === "win32" ? "tsrs.exe" : "tsrs";

/** npm's tsrs/bin/tsrs is a Node launcher. Its platform package holds the Rust executable and standard libraries. */
function platformBinary(modules: string): string | null {
	const suffix = process.platform === "linux" ? (isMuslLinux() ? "-musl" : "-gnu") : "";
	const relative = path.join("@tsrs", `${process.platform}-${process.arch}${suffix}`, executable);
	const pkg = path.join(modules, "tsrs");
	if (fs.existsSync(path.join(pkg, "package.json"))) {
		// pnpm isolates the platform dependency beside the real package, not the project symlink.
		const real = fs.realpathSync(pkg);
		const nested = path.join(real, "node_modules", relative);
		if (isExecutable(nested)) return nested;
		const sibling = path.join(path.dirname(real), relative);
		if (isExecutable(sibling)) return sibling;
	}
	const hoisted = path.join(modules, relative);
	return isExecutable(hoisted) ? hoisted : null;
}

/** Use only installed tools. Bun.resolveSync can select an unrelated package from Bun's global install cache. */
export function resolveTsrs(cwd: string, options?: Pick<WhichOptions, "PATH" | "cache">): string | null {
	if (process.env.TSRS_BINARY) {
		const override = path.resolve(cwd, process.env.TSRS_BINARY);
		return isExecutable(override) ? override : null;
	}
	const require = createRequire(path.resolve(cwd, "package.json"));
	for (const modules of require.resolve.paths("tsrs") ?? []) {
		const native = platformBinary(modules);
		if (native) return native;
		const local = path.join(modules, ".bin", executable);
		if (isExecutable(local)) return local;
	}
	const command = $which("tsrs", options);
	if (!command) return null;
	const bin = path.dirname(command);
	// npm global installs use <prefix>/node_modules on Windows and <prefix>/lib/node_modules on Unix.
	const modules =
		process.platform === "win32" ? path.join(bin, "node_modules") : path.resolve(bin, "../lib/node_modules");
	return platformBinary(modules) ?? command;
}
