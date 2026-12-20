/**
 * Linux child-subreaper supervisor for `ptree.spawn(..., { subreaper: true })`.
 *
 * Kept free of `@oh-my-soup/pi-natives` and `env.ts` so compiled binaries can
 * dispatch {@link PTREE_SUBREAPER_SELECTOR} before profile bootstrap or native
 * addon extraction without `BUN_BE_BUN=1` (which Bun AOT executables reject).
 */
import { dlopen, FFIType } from "bun:ffi";

export const LINUX_SUBREAPER_COMMAND_ENV = "OMS_PTREE_SUBREAPER_COMMAND";
export const LINUX_SUBREAPER_BUN_BE_BUN_ENV = "OMS_PTREE_SUBREAPER_BUN_BE_BUN";

const PR_SET_CHILD_SUBREAPER = 36;
const WNOHANG = 1;

/**
 * Build the inline Linux child-subreaper script used when running uncompiled
 * under plain `bun` (source mode, `bun test`, SDK).
 *
 * @internal Exported so tests can force a missing first libc soname and verify
 * the loader continues to the next candidate.
 */
export function createLinuxSubreaperScript(libcCandidates: readonly string[] = ["libc.so.6", "libc.so"]): string {
	return `
import { dlopen, FFIType } from "bun:ffi";

let libc;
for (const soname of ${JSON.stringify(libcCandidates)}) {
	try {
		libc = dlopen(soname, {
			prctl: {
				args: [FFIType.i32, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u64],
				returns: FFIType.i32,
			},
			waitpid: {
				args: [FFIType.i32, FFIType.ptr, FFIType.i32],
				returns: FFIType.i32,
			},
		});
		break;
	} catch {}
}
if (!libc) throw new Error("failed to load libc for Linux child supervision");

if (libc.symbols.prctl(${PR_SET_CHILD_SUBREAPER}, 1, 0, 0, 0) !== 0) {
	throw new Error("failed to become a Linux child subreaper");
}

const commandJson = Bun.env.${LINUX_SUBREAPER_COMMAND_ENV};
if (!commandJson) throw new Error("missing supervised command");
const callerBunBeBun = Bun.env.${LINUX_SUBREAPER_BUN_BE_BUN_ENV};
delete Bun.env.${LINUX_SUBREAPER_COMMAND_ENV};
delete Bun.env.${LINUX_SUBREAPER_BUN_BE_BUN_ENV};
if (callerBunBeBun === undefined) delete Bun.env.BUN_BE_BUN;
else Bun.env.BUN_BE_BUN = callerBunBeBun;
const command = JSON.parse(commandJson);
const child = Bun.spawn(command, {
	stdin: "inherit",
	stdout: "pipe",
	stderr: "pipe",
	windowsHide: true,
	env: Bun.env,
});

async function relay(stream, destination) {
	const writer = destination.writer();
	for await (const chunk of stream) writer.write(chunk);
	await writer.flush();
}

function hasLiveChildren() {
	let childPid;
	do {
		childPid = libc.symbols.waitpid(-1, null, ${WNOHANG});
	} while (childPid > 0);
	return childPid === 0;
}

const [exitCode] = await Promise.all([
	child.exited,
	relay(child.stdout, Bun.stdout),
	relay(child.stderr, Bun.stderr),
]);
while (hasLiveChildren()) await Bun.sleep(10);
process.exit(exitCode ?? 1);
`;
}

/**
 * Run the Linux child-subreaper supervisor directly inside the current process.
 * Invoked by compiled binaries when started with `PTREE_SUBREAPER_SELECTOR`.
 */
export async function runLinuxSubreaper(libcCandidates: readonly string[] = ["libc.so.6", "libc.so"]): Promise<never> {
	let libc:
		| {
				symbols: {
					prctl(option: number, arg2: number, arg3: number, arg4: number, arg5: number): number;
					waitpid(pid: number, status: null, options: number): number;
				};
		  }
		| undefined;
	for (const soname of libcCandidates) {
		try {
			libc = dlopen(soname, {
				prctl: {
					args: [FFIType.i32, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u64],
					returns: FFIType.i32,
				},
				waitpid: {
					args: [FFIType.i32, FFIType.ptr, FFIType.i32],
					returns: FFIType.i32,
				},
			});
			break;
		} catch {
			// Try the next libc candidate.
		}
	}
	if (!libc) throw new Error("failed to load libc for Linux child supervision");

	if (libc.symbols.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) !== 0) {
		throw new Error("failed to become a Linux child subreaper");
	}

	const commandJson = Bun.env[LINUX_SUBREAPER_COMMAND_ENV];
	if (!commandJson) throw new Error("missing supervised command");
	const callerBunBeBun = Bun.env[LINUX_SUBREAPER_BUN_BE_BUN_ENV];
	delete Bun.env[LINUX_SUBREAPER_COMMAND_ENV];
	delete Bun.env[LINUX_SUBREAPER_BUN_BE_BUN_ENV];
	if (callerBunBeBun === undefined) delete Bun.env.BUN_BE_BUN;
	else Bun.env.BUN_BE_BUN = callerBunBeBun;

	const command = JSON.parse(commandJson) as string[];
	const child = Bun.spawn(command, {
		stdin: "inherit",
		stdout: "pipe",
		stderr: "pipe",
		windowsHide: true,
		env: Bun.env,
	});

	async function relay(stream: ReadableStream<Uint8Array>, destination: typeof Bun.stdout): Promise<void> {
		const writer = destination.writer();
		for await (const chunk of stream) writer.write(chunk);
		await writer.flush();
	}

	function hasLiveChildren(): boolean {
		let childPid: number;
		do {
			childPid = libc!.symbols.waitpid(-1, null, WNOHANG);
		} while (childPid > 0);
		return childPid === 0;
	}

	const [exitCode] = await Promise.all([
		child.exited,
		relay(child.stdout, Bun.stdout),
		relay(child.stderr, Bun.stderr),
	]);
	while (hasLiveChildren()) await Bun.sleep(10);
	process.exit(exitCode ?? 1);
}
