#!/usr/bin/env bun

import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { type PtyRunResult, PtySession } from "../packages/natives/native/index.js";

const TRANSCRIPT_MARKER = "ArtifactSmokeTranscript";
const TRANSCRIPT_TIMEOUT_MS = 30_000;
const PROCESS_TIMEOUT_MS = 45_000;
const STRIPPED_ENV_KEYS = new Set([
	"PI_CODING_AGENT_DIR",
	"OMS_PROFILE",
	"PI_PROFILE",
	"OMS_SERVICE_CHILD",
	"XDG_CONFIG_HOME",
	"XDG_CACHE_HOME",
	"XDG_STATE_HOME",
	"XDG_RUNTIME_DIR",
]);

interface RunOutcome {
	result?: PtyRunResult;
	error?: unknown;
}

function usage(): never {
	throw new Error("Usage: bun scripts/ci-release-interactive-smoke.ts <binary> [--alpine | --container <image>]");
}

function cleanEnvironment(overrides: Record<string, string>): Record<string, string> {
	const inherited = Object.fromEntries(
		Object.entries(process.env).filter(
			(entry): entry is [string, string] => entry[1] !== undefined && !STRIPPED_ENV_KEYS.has(entry[0]),
		),
	);
	return { ...inherited, ...overrides };
}

function outputTail(output: string): string {
	return Bun.stripANSI(output).replaceAll("\r", "").slice(-4_000);
}

async function waitForTranscript(outcome: Promise<RunOutcome>, output: () => string): Promise<void> {
	let settled: RunOutcome | undefined;
	void outcome.then(value => {
		settled = value;
	});
	const deadline = Date.now() + TRANSCRIPT_TIMEOUT_MS;
	while (!output().includes(TRANSCRIPT_MARKER)) {
		if (settled) {
			if (settled.error) throw settled.error;
			throw new Error(`release binary exited before rendering the resumed transcript:\n${outputTail(output())}`);
		}
		if (Date.now() >= deadline) {
			throw new Error(
				`release binary did not render the resumed transcript within ${TRANSCRIPT_TIMEOUT_MS}ms:\n${outputTail(output())}`,
			);
		}
		await Bun.sleep(25);
	}
}

async function removeTempRoot(dir: string): Promise<void> {
	try {
		await fs.rm(dir, { recursive: true, force: true });
	} catch (error) {
		// Windows refuses to delete files a background oms process still has
		// loaded. That is leftover temp data, not a failed smoke test.
		const code = (error as NodeJS.ErrnoException).code;
		if (process.platform !== "win32" || (code !== "EPERM" && code !== "EBUSY")) throw error;
		console.warn(`release-interactive-smoke: left ${dir} behind (${code})`);
	}
}

const [binaryArg, ...flags] = process.argv.slice(2);
let containerImage: string | undefined;
if (flags.length === 1 && flags[0] === "--alpine") containerImage = "alpine:3.22";
else if (flags.length === 2 && flags[0] === "--container" && flags[1]) containerImage = flags[1];
else if (flags.length !== 0) usage();
if (!binaryArg) usage();
const alpine = containerImage?.startsWith("alpine:") ?? false;
const binary = path.resolve(binaryArg);
await fs.access(binary);

// macOS caps Unix socket paths at 104 bytes, and its per-user TMPDIR alone uses
// about half of that before `home/.oms/agent/service/service.sock` is appended.
const tempRoot = process.platform === "darwin" ? "/tmp" : os.tmpdir();
const root = await fs.mkdtemp(path.join(tempRoot, "oms-release-interactive-"));
const home = path.join(root, "home");
const localAppData = path.join(root, "local");
const dataHome = path.join(root, "xdg");
const configHome = path.join(root, "config");
const cacheHome = path.join(root, "cache");
await Promise.all([
	fs.mkdir(home),
	fs.mkdir(localAppData),
	fs.mkdir(dataHome),
	fs.mkdir(configHome),
	fs.mkdir(cacheHome),
]);

const sessionPath = path.join(root, "release-smoke.jsonl");
const sessionCwd = containerImage ? "/work" : root;
const timestamp = "2026-01-01T00:00:00.000Z";
await fs.writeFile(
	sessionPath,
	[
		JSON.stringify({
			type: "session",
			id: "00000000-0000-4000-8000-000000000001",
			timestamp,
			cwd: sessionCwd,
			provider: "openai",
			modelId: "gpt-5.1",
			thinkingLevel: "off",
		}),
		JSON.stringify({
			type: "message",
			timestamp,
			message: {
				role: "user",
				content: [{ type: "text", text: TRANSCRIPT_MARKER }],
				timestamp: Date.parse(timestamp),
			},
		}),
		"",
	].join("\n"),
);

const application = containerImage ? "docker" : binary;
const containerSetup = alpine ? "apk add --no-cache ca-certificates libstdc++ libgcc >/dev/null; " : "";
const args = containerImage
	? [
			"run",
			"--rm",
			"-i",
			"-t",
			"-v",
			`${binary}:/usr/local/bin/oms:ro`,
			"-v",
			`${root}:/work`,
			containerImage,
			"sh",
			"-ec",
			`${containerSetup}mkdir -p /tmp/home /tmp/xdg /tmp/config /tmp/cache; exec env HOME=/tmp/home XDG_DATA_HOME=/tmp/xdg XDG_CONFIG_HOME=/tmp/config XDG_CACHE_HOME=/tmp/cache TERM=xterm-256color oms --resume /work/release-smoke.jsonl`,
		]
	: ["--resume", sessionPath];
const env = cleanEnvironment({
	HOME: home,
	USERPROFILE: home,
	LOCALAPPDATA: localAppData,
	XDG_DATA_HOME: dataHome,
	XDG_CONFIG_HOME: configHome,
	XDG_CACHE_HOME: cacheHome,
	TERM: "xterm-256color",
});

const pty = new PtySession();
let output = "";
let outcome: Promise<RunOutcome> | undefined;
let completed = false;
try {
	const run = pty.startArgv(
		{
			application,
			args,
			cwd: root,
			env,
			cols: 120,
			rows: 30,
			timeoutMs: PROCESS_TIMEOUT_MS,
		},
		(error, chunk) => {
			if (error) output += `\nPTY read error: ${error.message}\n`;
			output += chunk;
			if (output.length > 2_000_000) output = output.slice(-1_000_000);
		},
	);
	outcome = run.then<RunOutcome, RunOutcome>(
		result => ({ result }),
		error => ({ error }),
	);
	void outcome.then(() => {
		completed = true;
	});
	await waitForTranscript(outcome, () => output);
	pty.write("/exit\r");
	const finished = await outcome;
	if (finished.error) throw finished.error;
	if (!finished.result || finished.result.exitCode !== 0 || finished.result.cancelled || finished.result.timedOut) {
		throw new Error(
			`release binary did not accept /exit and stop cleanly: ${JSON.stringify(finished.result)}\n${outputTail(output)}`,
		);
	}
	console.log("release-interactive-smoke: ok");
} catch (error) {
	if (outcome && !completed) pty.kill();
	if (outcome) await outcome;
	throw error;
} finally {
	await removeTempRoot(root);
}
