// A real exec boundary and external fd reader distinguish inherited descriptors from shell redirection.
import { expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { pathToFileURL } from "node:url";
import { Process, ProcessStatus } from "@oh-my-soup/pi-natives";
import { runShellCommand } from "../src/config/resolve-config-value";
import { TempDir } from "@oh-my-soup/pi-utils";

const resolverUrl = pathToFileURL(path.join(import.meta.dir, "../src/config/resolve-config-value.ts")).href;

/**
 * Budget for the descendant-escape oracles below. The command must outlive it
 * (each keeps its shell alive with `sleep 10` and its worker with `sleep 30`),
 * so the timeout always fires with the descendant alive — but it must also
 * cover starting a `sh` and a worker script on a loaded CI runner, because
 * those oracles wait for the worker *inside* the timed command. 150 ms did not,
 * and the tests flaked whenever the worker lost the race (#10259).
 */
const ESCAPE_TIMEOUT_MS = 3000;

/** How long a killed descendant may take to actually leave `Running`. */
const DEATH_GRACE_MS = 2000;

/**
 * Assert an escaped descendant does not survive the timeout.
 *
 * Sampling `status()` once on the tick `runShellCommand` resolves is racy in
 * the *failing* direction: signal delivery and reaping are asynchronous, so a
 * descendant that is being killed can still read `Running` for a few
 * milliseconds. Await the native exit signal instead of polling: OS process
 * termination cannot be advanced with a fake JavaScript clock. The worker
 * `sleep 30`s beyond this grace window if the product genuinely fails to kill it.
 */
async function expectDescendantDead(escaped: Process | null, pid: number, label: string): Promise<void> {
	await escaped?.waitForExit({ timeoutMs: DEATH_GRACE_MS });
	expect(escaped?.status(), `${label} descendant ${pid} survived the timeout`).not.toBe(ProcessStatus.Running);
}

test.skipIf(process.platform === "win32")(
	"config !command children cannot read descriptors the launcher passed oms",
	async () => {
		using dir = TempDir.createSync("oms-config-fd-");
		const canaryPath = dir.join("canary.txt");
		const spyPath = dir.join("fd3-spy.sh");
		await Bun.write(canaryPath, "CANARY-THAT-MUST-NOT-RESOLVE");
		await Bun.write(spyPath, "#!/usr/bin/env bash\ncat <&3\n");
		await fs.chmod(spyPath, 0o755);

		// The child receives fd 3 the way a launcher would pass one: an extra
		// stdio entry, dup2'd in regardless of close-on-exec state.
		const canary = await fs.open(canaryPath, "r");
		try {
			const script = `import { resolveConfigValue } from ${JSON.stringify(resolverUrl)};
const control = await resolveConfigValue("!echo positive-control-ok");
console.log(control === "positive-control-ok" ? "CONTROL-OK" : "CONTROL-BAD:" + control);
const value = await resolveConfigValue("!${spyPath}");
console.log(value === undefined ? "RESOLVED-UNDEFINED" : "LEAKED:" + value);
`;
			const proc = Bun.spawn({
				cmd: [process.execPath, "--eval", script],
				cwd: process.cwd(),
				stdio: ["ignore", "pipe", "pipe", canary.fd],
				timeout: 15_000,
			});
			const [stdout, exitCode] = await Promise.all([new Response(proc.stdout).text(), proc.exited]);
			expect(exitCode, stdout).toBe(0);
			const lines = stdout.trim().split("\n");
			expect(lines[0], "positive control: commands must still resolve").toBe("CONTROL-OK");
			expect(lines[1], "fd oracle: the canary must not resolve").toBe("RESOLVED-UNDEFINED");
		} finally {
			await canary.close();
		}
	},
);

test.skipIf(process.platform === "win32")("a timed-out !command kills its child process", async () => {
	using dir = TempDir.createSync("oms-config-treekill-");
	const root = dir.path();
	const pidFile = path.join(root, "child.pid");
	let child: Process | null = null;
	try {
		const result = await runShellCommand(`sleep 30 & echo $! > "${pidFile}"; wait`, 150);
		expect(result).toBeUndefined();

		const pid = Number.parseInt((await Bun.file(pidFile).text()).trim(), 10);
		child = Process.fromPid(pid);
		await expectDescendantDead(child, pid, "backgrounded");
	} finally {
		child?.killTree(9);
	}
});

test.skipIf(process.platform === "win32")(
	"a timed-out !command kills descendants reparented before the timeout",
	async () => {
		using dir = TempDir.createSync("oms-config-reparented-");
		const root = dir.path();
		const pidFile = path.join(root, "escaped.pid");
		const worker = path.join(root, "escaped-worker.sh");
		await fs.writeFile(worker, `#!/bin/sh\necho $$ > "${pidFile}"\nsleep 30\n`, { mode: 0o755 });

		let escaped: Process | null = null;
		try {
			// The intermediate shell exits immediately after backgrounding the
			// worker. Waiting for its pid file makes the worker exist before the
			// resolver timeout fires, while PID-tree traversal can no longer find
			// it. The wait sleeps rather than spinning on `:`: a spin burns the
			// core the worker needs, and the wait runs inside the timed command,
			// so it competes with the very budget it must finish within (#10259).
			const command = `sh -c '"${worker}" &' & until [ -s "${pidFile}" ]; do sleep 0.01; done; sleep 10`;
			const result = await runShellCommand(command, ESCAPE_TIMEOUT_MS);
			expect(result).toBeUndefined();

			const pid = Number.parseInt((await Bun.file(pidFile).text()).trim(), 10);
			escaped = Process.fromPid(pid);
			await expectDescendantDead(escaped, pid, "reparented");
		} finally {
			escaped?.killTree(9);
		}
	},
);

test.skipIf(process.platform !== "linux")(
	"a timed-out !command kills descendants that leave the isolated session",
	async () => {
		using dir = TempDir.createSync("oms-config-session-escape-");
		const root = dir.path();
		const pidFile = path.join(root, "escaped.pid");
		const worker = path.join(root, "escaped-worker.sh");
		await fs.writeFile(worker, `#!/bin/sh\necho $$ > "${pidFile}"\nexec sleep 30\n`, { mode: 0o755 });

		let escaped: Process | null = null;
		try {
			// `setsid` moves the intermediate into a new session, then that
			// intermediate backgrounds the worker and exits. The worker is no
			// longer in the resolver shell's PID tree or original process group.
			// Same yielding wait as the reparented oracle above (#10259).
			const command = `setsid sh -c '"${worker}" &' </dev/null >/dev/null 2>&1 & until [ -s "${pidFile}" ]; do sleep 0.01; done; sleep 10`;
			const result = await runShellCommand(command, ESCAPE_TIMEOUT_MS);
			expect(result).toBeUndefined();

			const pid = Number.parseInt((await Bun.file(pidFile).text()).trim(), 10);
			escaped = Process.fromPid(pid);
			await expectDescendantDead(escaped, pid, "session-escaping");
		} finally {
			escaped?.killTree(9);
		}
	},
);

test.skipIf(process.platform === "win32")(
	"a timed-out !command hard-kills descendants that ignore SIGTERM",
	async () => {
		using dir = TempDir.createSync("oms-config-treekill-term-");
		const root = dir.path();
		const pidFile = path.join(root, "descendant.pid");
		const worker = path.join(root, "term-ignoring-worker.sh");
		// The ignored TERM disposition survives `exec`, so the recorded pid is
		// the `sleep` that must be hard-killed; it would outlive the test.
		await fs.writeFile(worker, `#!/bin/sh\ntrap '' TERM\necho $$ > "${pidFile}"\nexec sleep 30\n`, {
			mode: 0o755,
		});

		let descendant: Process | null = null;
		try {
			// Parity with the executeShell contract (natives native.test.ts "should
			// SIGKILL workloads that ignore SIGTERM on timeout"): the timeout must
			// hard-kill the whole tree. The pid-file wait runs inside the timed
			// command, so it needs the same budget as the other escape cases (#10259).
			const command = `"${worker}" & until [ -s "${pidFile}" ]; do sleep 0.01; done; sleep 10`;
			const result = await runShellCommand(command, ESCAPE_TIMEOUT_MS);
			expect(result).toBeUndefined();

			const pid = Number.parseInt((await Bun.file(pidFile).text()).trim(), 10);
			descendant = Process.fromPid(pid);
			await expectDescendantDead(descendant, pid, "SIGTERM-ignoring");
		} finally {
			descendant?.killTree(9);
		}
	},
);

test.skipIf(process.platform === "win32")("resolves !commands when PATH omits the shell entirely", async () => {
	// A launcher may supply a minimal tool-only PATH; the resolver must still
	// find the OS shell. Probing in a subprocess so the stripped PATH cannot
	// affect this test process's own spawns.
	const script = `import { runShellCommand } from ${JSON.stringify(resolverUrl)};
const value = await runShellCommand("echo pathless-ok", 5_000);
console.log(value === "pathless-ok" ? "PATHLESS-OK" : "PATHLESS-BAD:" + value);`;
	using dir = TempDir.createSync("oms-no-sh-in-path-");
	const proc = Bun.spawn({
		cmd: [process.execPath, "--eval", script],
		cwd: process.cwd(),
		env: { ...Bun.env, PATH: dir.path() },
		stdio: ["ignore", "pipe", "pipe"],
		timeout: 15_000,
	});
	const [stdout, exitCode] = await Promise.all([new Response(proc.stdout).text(), proc.exited]);
	expect(exitCode, stdout).toBe(0);
	expect(stdout.trim()).toBe("PATHLESS-OK");
});
