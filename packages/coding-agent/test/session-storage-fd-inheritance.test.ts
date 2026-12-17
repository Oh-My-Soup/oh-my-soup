/**
 * Session transcripts and the rotating log must not reach bash tool children (#13224: Bun's `fs.open*`
 * omitted `O_CLOEXEC` before 1.4.3). `sh -c` is required — a bare `ls` is an in-process builtin. The
 * spawned bun gets an inheritable control fd 3, which must reach the child so the check is not vacuous.
 */
import { expect, test } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { dlopen, FFIType } from "bun:ffi";
import { pathToFileURL } from "node:url";
import { TempDir } from "@oh-my-soup/pi-utils";

const sessionStorageUrl = pathToFileURL(path.join(import.meta.dir, "../src/session/session-storage.ts")).href;

test.skipIf(process.platform !== "linux")("bash tool children never inherit session or log descriptors", async () => {
	await using root = TempDir.createSync("oms-session-fd-");
	const transcript = root.join("session.jsonl");
	const logsDir = root.join("logs");
	const control = root.join("control.jsonl");

	const script = `import { Shell } from "@oh-my-soup/pi-natives";
import { RotatingFileSink } from "@oh-my-soup/pi-utils/logger/rotating-file";
import * as fsp from "node:fs/promises";
import { FileSessionStorage } from ${JSON.stringify(sessionStorageUrl)};

const writer = new FileSessionStorage().openWriter(${JSON.stringify(transcript)});
await writer.append('{"type":"session_start"}\\n');
await fsp.mkdir(${JSON.stringify(logsDir)}, { recursive: true });
const logSink = new RotatingFileSink({
	directory: ${JSON.stringify(logsDir)},
	filenamePrefix: "oms",
	filenameSuffix: String(process.pid),
	maxBytes: 1 << 20,
	maxFiles: 2,
});
logSink.write("entry");

let output = "";
try {
	await new Shell().run({ command: "/bin/sh -c 'ls -l /proc/$$/fd'", cwd: ${JSON.stringify(root.path())} }, (_err, chunk) => {
		output += chunk;
	});
} finally {
	logSink.close();
	await writer.close();
}
process.stdout.write(output);
`;

	const controlFd = fs.openSync(control, "a");
	// Make the positive control explicitly inheritable, independent of Bun's
	// default close-on-exec flags.
	const libc = dlopen("libc.so.6", {
		fcntl: { args: [FFIType.i32, FFIType.i32, FFIType.i32], returns: FFIType.i32 },
	});
	let stdout: string;
	let stderr: string;
	let exitCode: number;
	try {
		if (libc.symbols.fcntl(controlFd, 2, 0) !== 0) {
			throw new Error("fcntl(F_SETFD, 0) failed for control descriptor");
		}
		const proc = Bun.spawn({
			cmd: [process.execPath, "--eval", script],
			cwd: path.join(import.meta.dir, ".."),
			stdio: ["ignore", "pipe", "pipe", controlFd],
			timeout: 30_000,
		});
		[stdout, stderr, exitCode] = await Promise.all([
			new Response(proc.stdout).text(),
			new Response(proc.stderr).text(),
			proc.exited,
		]);
	} finally {
		fs.closeSync(controlFd);
		libc.close();
	}

	expect(exitCode, `${stdout}\n${stderr}`).toBe(0);
	const inherited = stdout
		.split("\n")
		.filter(line => line.includes(root.path()))
		.join("\n");
	expect(inherited, `control: an inheritable descriptor must reach the child\n${stdout}`).toContain(control);
	expect(inherited).not.toContain(transcript);
	expect(inherited).not.toMatch(/oms\.[\d-]+\.\d+\.log/);
});
