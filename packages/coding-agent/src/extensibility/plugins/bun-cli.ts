import { getManagedBunEnv, resolveBunCliInvocation } from "@oh-my-soup/pi-utils";
import { resolveExecutablePath } from "../../subprocess/worker-client";

/** Exit code and captured output of one Bun package-manager invocation. */
export interface BunCliResult {
	readonly exitCode: number;
	readonly stdout: string;
	readonly stderr: string;
}

/**
 * Runs Bun's CLI (`bun <args>`) in `cwd` for plugin install/update/uninstall.
 *
 * Uses `resolveBunCliInvocation`: source/bundle installs run under `bun`,
 * non-AOT compiled binaries re-enter with `BUN_BE_BUN=1` (#15480), and native
 * Bun AOT binaries (which omit the Bun CLI frontend) resolve an external `bun`.
 */
export async function runBunCli(args: readonly string[], cwd: string): Promise<BunCliResult> {
	const managedEnv = getManagedBunEnv();
	const invocation = resolveBunCliInvocation({
		compiledExecutable: resolveExecutablePath(),
		env: managedEnv,
	});
	const proc = Bun.spawn([invocation.executable, ...args], {
		cwd,
		env: { ...managedEnv, ...invocation.env },
		stdin: "ignore",
		stdout: "pipe",
		stderr: "pipe",
		windowsHide: true,
	});
	// Drain both pipes concurrently with exit: awaiting `exited` first deadlocks
	// once a chatty install fills the OS pipe buffer.
	const [exitCode, stdout, stderr] = await Promise.all([
		proc.exited,
		new Response(proc.stdout).text(),
		new Response(proc.stderr).text(),
	]);
	return { exitCode, stdout, stderr };
}
