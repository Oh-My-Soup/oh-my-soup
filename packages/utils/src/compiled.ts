/**
 * Lightweight build-mode predicates with zero side effects or package imports,
 * safe to call before profile bootstrap or native addon loading.
 */

/**
 * Whether this process is executing from a standalone Bun compiled executable
 * rather than source or an npm bundle under plain `bun`.
 */
export function isCompiledBinary(): boolean {
	if (process.env.PI_COMPILED || Bun.env.PI_COMPILED) return true;
	const url = import.meta.url;
	return url.includes("$bunfs") || url.includes("~BUN") || url.includes("%7EBUN");
}

/**
 * Whether this process is executing from a Bun AOT (`--aot`) compiled binary.
 *
 * AOT binaries omit the Bun CLI frontend, so re-entering `process.execPath`
 * with `BUN_BE_BUN=1` exits with code 70 instead of running `bun`.
 */
export function isAotBinary(): boolean {
	return process.env.PI_AOT === "true" || Bun.env.PI_AOT === "true";
}
