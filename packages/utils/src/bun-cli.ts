/**
 * Resolves how to invoke Bun's package-manager/runtime CLI (`bun <args>`).
 *
 * - Source/bundle mode: `process.execPath` is already `bun`.
 * - Non-AOT compiled binaries: re-entering the binary with `BUN_BE_BUN=1` runs
 *   its embedded Bun CLI without requiring a separate `bun` install.
 * - Bun AOT compiled binaries (`PI_AOT=true`): the standalone runtime strips
 *   the Bun CLI frontend and rejects `BUN_BE_BUN=1` with exit code 70, so we
 *   resolve an external `bun` executable from PATH or standard install dirs.
 */
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { isAotBinary, isCompiledBinary } from "./compiled";
import { getBunStubDir } from "./dirs";
import { isExecutable } from "./executable";
import { $which } from "./which";

export interface BunCliInvocation {
	readonly executable: string;
	readonly env: Record<string, string>;
}

export interface ResolveBunCliOptions {
	/** Compiled executable path override (e.g. `resolveExecutablePath()`). */
	readonly compiledExecutable?: string;
	/** Explicit environment used to inspect `PATH` and `BUN_INSTALL`. */
	readonly env?: Record<string, string | undefined>;
	/** Test seam for compiled-binary mode. */
	readonly compiled?: boolean;
	/** Test seam for AOT-binary mode. */
	readonly aot?: boolean;
	/** Test seam for PATH lookup. */
	readonly which?: (command: string, searchPath?: string) => string | null;
	/** Test seam for executable existence check. */
	readonly isExecutable?: (candidate: string) => boolean;
}

function sameResolvedPath(left: string, right: string): boolean {
	if (left === right) return true;
	try {
		return fs.realpathSync(left) === fs.realpathSync(right);
	} catch {
		return path.resolve(left) === path.resolve(right);
	}
}

function isInsideDir(filePath: string, dirPath: string): boolean {
	const rel = path.relative(path.resolve(dirPath), path.resolve(filePath));
	return rel !== "" && !rel.startsWith("..") && !path.isAbsolute(rel);
}

/**
 * Resolve an external `bun` CLI binary suitable for package-manager commands
 * from an AOT compiled executable, excluding `process.execPath` and oms's own
 * eval stub.
 */
export function findExternalBunExecutable(options: ResolveBunCliOptions = {}): string | null {
	const env = options.env ?? process.env;
	const searchPath = env.PATH ?? env.Path;
	const lookup = options.which ?? ((command, pathEnv) => $which(command, pathEnv ? { PATH: pathEnv } : undefined));
	const checkExecutable = options.isExecutable ?? isExecutable;
	const selfExecutable = options.compiledExecutable ?? process.execPath;
	const stubDir = getBunStubDir();
	const binName = process.platform === "win32" ? "bun.exe" : "bun";

	const candidates: string[] = [];
	const fromPath = lookup("bun", searchPath);
	if (fromPath) candidates.push(fromPath);

	const bunInstall = env.BUN_INSTALL?.trim();
	if (bunInstall) candidates.push(path.join(bunInstall, "bin", binName));

	const home = os.homedir();
	candidates.push(path.join(home, ".bun", "bin", binName));
	candidates.push(path.join(home, ".local", "bin", binName));
	if (process.platform !== "win32") {
		candidates.push("/usr/local/bin/bun");
		candidates.push("/opt/homebrew/bin/bun");
	}

	const seen = new Set<string>();
	for (const candidate of candidates) {
		if (!candidate || seen.has(candidate)) continue;
		seen.add(candidate);
		if (isInsideDir(candidate, stubDir)) continue;
		if (sameResolvedPath(candidate, selfExecutable)) continue;
		if (checkExecutable(candidate)) return candidate;
	}
	return null;
}

/**
 * Resolve the executable and extra env vars needed to run `bun <args>`.
 *
 * @throws when running inside a Bun AOT binary and no external `bun` binary is installed.
 */
export function resolveBunCliInvocation(options: ResolveBunCliOptions = {}): BunCliInvocation {
	const compiled = options.compiled ?? isCompiledBinary();
	if (!compiled) {
		return { executable: process.execPath, env: {} };
	}
	const aot = options.aot ?? isAotBinary();
	if (!aot) {
		return {
			executable: options.compiledExecutable ?? process.execPath,
			env: { BUN_BE_BUN: "1" },
		};
	}
	const externalBun = findExternalBunExecutable(options);
	if (!externalBun) {
		throw new Error(
			"Bun CLI is not installed. Native AOT OMS binaries do not embed the Bun package-manager CLI; " +
				"install Bun from https://bun.sh and ensure `bun` is on PATH, then retry.",
		);
	}
	return { executable: externalBun, env: {} };
}
