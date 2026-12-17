import { AsyncLocalStorage } from "node:async_hooks";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { type AgentTool, validateAgentToolArguments } from "@oh-my-soup/pi-agent-core";
import { Process } from "@oh-my-soup/pi-natives";
import { isEnoent, logger, pathIsWithin, sanitizeText, untilAborted } from "@oh-my-soup/pi-utils";
import { abortableSource } from "@oh-my-soup/pi-utils/abortable";
import { ConcatSink } from "@oh-my-soup/pi-utils/stream";
import type { ResourceUsage } from "bun";
import { toolApprovalScopeToken } from "../approval-scope";
import type { BashToolInput } from "../bash";
import type { ToolSession } from "../index";
import { throwIfAborted, ToolError } from "../tool-errors";

// A bridge call traverses the actual Bash hooks and approval wrapper, but must never reach the shell.
// The reserved id also fails closed if an intermediary drops the async context.
const PREFIX = "oms-bench-approval-";
interface Approval {
	id: string;
	input: BashToolInput;
	session: ToolSession;
	signal: AbortSignal;
	outerScope: object | undefined;
	prompt: boolean;
	accepted: boolean;
}
const pending = new AsyncLocalStorage<Approval>();

export function acceptBenchmarkApproval(
	id: string,
	input: BashToolInput,
	session: ToolSession,
	signal?: AbortSignal,
): boolean {
	const request = pending.getStore();
	if (!request && !id.startsWith(PREFIX)) return false;
	if (
		!request ||
		request.accepted ||
		id !== request.id ||
		session !== request.session ||
		signal !== request.signal ||
		!Bun.deepEquals(input, request.input, true)
	) {
		throw new ToolError("Benchmark authorization changed or expired; refusing shell execution.");
	}
	throwIfAborted(signal);
	if (request.prompt && request.outerScope === toolApprovalScopeToken()) {
		throw new ToolError("Benchmark requires interactive Bash approval.");
	}
	request.accepted = true;
	return true;
}

export async function authorizeBenchmark(
	session: ToolSession,
	bash: AgentTool,
	input: BashToolInput,
	prompt: boolean,
	signal: AbortSignal,
): Promise<void> {
	throwIfAborted(signal);
	const id = PREFIX + crypto.randomUUID();
	const args = validateAgentToolArguments(
		bash,
		{ type: "toolCall", name: "bash", id, arguments: { ...input } },
		"payload",
	);
	const request: Approval = {
		id,
		input,
		session,
		signal,
		outerScope: toolApprovalScopeToken(),
		prompt,
		accepted: false,
	};
	const result = await untilAborted(signal, () =>
		pending.run(request, () => bash.execute(id, args, signal, undefined, session.getToolContext?.())),
	);
	throwIfAborted(signal);
	if (result.isError || !request.accepted) throw new ToolError("Bash did not authorize this benchmark.");
}

const MAX_BYTES = 1024 * 1024;
const EMPTY = new Uint8Array();

async function capture(stream: ReadableStream<Uint8Array>, label: string, signal: AbortSignal): Promise<Uint8Array> {
	const bytes = new ConcatSink();
	let size = 0;
	for await (const chunk of abortableSource(stream, signal)) {
		size += chunk.length;
		if (size > MAX_BYTES) throw new ToolError(`${label} exceeded 1 MiB; comparison incomplete.`);
		bytes.append(chunk);
	}
	return bytes.flush() ?? EMPTY;
}

/** A leftover file from the previous variant is not evidence that this run produced it. */
async function fileStamp(cwd: string, file: string): Promise<{ key: string; size: number } | undefined> {
	if (!pathIsWithin(cwd, file, { throughMissing: true })) throw new ToolError(`Snapshot outside workspace: ${file}`);
	const stat = await fs.lstat(file, { bigint: true }).catch(error => {
		if (!isEnoent(error)) throw error;
	});
	if (!stat) return undefined;
	if (!stat.isFile() || stat.nlink !== 1n)
		throw new ToolError(`Snapshot requires a regular file without links: ${file}`);
	if (stat.size > MAX_BYTES) throw new ToolError(`Snapshot exceeds 1 MiB: ${file}`);
	const [root, resolved] = await Promise.all([fs.realpath(cwd), fs.realpath(file)]);
	if (path.relative(root, resolved) !== path.relative(cwd, file)) {
		throw new ToolError(`Snapshot path must not traverse symlinks: ${file}`);
	}
	return {
		key: `${stat.dev}:${stat.ino}:${stat.size}:${stat.mtimeNs}:${stat.ctimeNs}`,
		size: Number(stat.size),
	};
}

interface Sample {
	wall: number;
	usage: ResourceUsage | undefined;
}
interface Observation {
	exit: string;
	output: Uint8Array[];
	sample: Sample;
}

export interface BenchmarkPlan {
	cwd: string;
	env: Record<string, string>;
	files: string[];
	names: string[];
	/** Each row is a fixed input; columns are variants in the original order. */
	cases: string[][][];
	warmups: number;
	samples: number;
	compare: boolean;
	beforeSpawn: () => void;
}

async function measure(plan: BenchmarkPlan, argv: string[], signal: AbortSignal): Promise<Observation> {
	const { cwd, env, files } = plan;
	const stamps = await Promise.all(files.map(file => fileStamp(cwd, file)));
	plan.beforeSpawn();
	throwIfAborted(signal);
	const cutoff = new AbortController();
	const streams = AbortSignal.any([signal, cutoff.signal]);
	const windows = process.platform === "win32";
	const start = performance.now();
	const child = Bun.spawn(argv, {
		cwd,
		env,
		stdin: "ignore",
		stdout: "pipe",
		stderr: "pipe",
		windowsHide: true,
		detached: !windows,
	});
	// Pin the Windows PID before exit; a descendant may keep either pipe open after the root dies.
	let root: Process | null = null;
	let result: Observation;
	try {
		if (windows && child.exitCode === null && child.signalCode === null) root = Process.fromPid(child.pid);
		const [wall, stdout, stderr] = await untilAborted(
			signal,
			Promise.all([
				child.exited.then(() => performance.now() - start),
				capture(child.stdout, "stdout", streams),
				capture(child.stderr, "stderr", streams),
			]),
		);
		result = {
			exit:
				typeof child.signalCode === "number"
					? `signal ${child.signalCode}`
					: (child.signalCode ?? `exit ${child.exitCode ?? "unknown"}`),
			output: [stdout, stderr],
			sample: { wall, usage: child.resourceUsage() },
		};
	} catch (error) {
		cutoff.abort();
		// Only the pinned Windows reference is safe to use after the leader exits.
		const running = () => child.exitCode === null && child.signalCode === null;
		try {
			if (!windows && running()) root = Process.fromPid(child.pid);
			root?.killTree();
		} catch (cause) {
			logger.warn("Benchmark process tree cleanup failed", { pid: child.pid, error: cause });
		}
		if (!windows && running()) {
			try {
				process.kill(-child.pid, "SIGKILL");
			} catch (cause) {
				if ((cause as NodeJS.ErrnoException).code !== "ESRCH") {
					logger.warn("Benchmark process group cleanup failed", { pid: child.pid, error: cause });
				}
			}
		}
		try {
			if (!child.killed && running()) child.kill("SIGKILL");
		} catch (cause) {
			logger.warn("Benchmark process cleanup failed", { pid: child.pid, error: cause });
		}
		await child.exited.catch(cause => {
			logger.warn("Benchmark process wait failed", { pid: child.pid, error: cause });
		});
		throw error;
	}
	for (const [i, file] of files.entries()) {
		throwIfAborted(signal);
		const stamp = await fileStamp(cwd, file);
		if (!stamp || stamp.key === stamps[i]?.key) throw new ToolError(`No fresh snapshot produced: ${file}`);
		const bytes = await Bun.file(file)
			.slice(0, MAX_BYTES + 1)
			.bytes();
		if (bytes.length !== stamp.size || stamp.key !== (await fileStamp(cwd, file))?.key) {
			throw new ToolError(`Snapshot changed while reading: ${file}`);
		}
		result.output.push(bytes);
	}
	return result;
}

function example(bytes: Uint8Array, offset: number): string {
	if (offset === bytes.length) return "EOF";
	const text = new TextDecoder().decode(bytes.subarray(offset, offset + 64));
	return `0x${bytes[offset].toString(16).padStart(2, "0")} ${JSON.stringify(sanitizeText(text))}`;
}

function differences(base: Observation, current: Observation, fields: string[]): string[] {
	const lines: string[] = [];
	if (base.exit !== current.exit) lines.push(`${base.exit} → ${current.exit}`);
	for (const [i, bytes] of current.output.entries()) {
		const expected = base.output[i];
		if (Buffer.compare(expected, bytes) === 0) continue;
		let offset = 0;
		while (expected[offset] === bytes[offset]) offset++;
		lines.push(`${fields[i]} byte ${offset}: ${example(expected, offset)} → ${example(bytes, offset)}`);
	}
	return lines;
}

function ascending(a: number, b: number): number {
	return a - b;
}

function median(sorted: number[]): number {
	const mid = Math.floor(sorted.length / 2);
	return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function metrics(samples: Sample[]): string {
	const walls = samples.map(sample => sample.wall).sort(ascending);
	const center = median(walls);
	const p95 = walls[Math.ceil(walls.length * 0.95) - 1];
	const mad = median(walls.map(value => Math.abs(value - center)).sort(ascending));
	const noise = center > 0 ? `${((100 * mad) / center).toFixed(1)}%` : "n/a";
	const parts = [`n=${walls.length} wall median ${center.toFixed(2)}ms p95 ${p95.toFixed(2)}ms MAD ${noise}`];
	// Bun can return bigint counters even when ResourceUsage declares numbers.
	function resource(
		label: string,
		read: (usage: ResourceUsage) => number | bigint | undefined,
		unit: string,
		scale = 1,
	): void {
		const values: number[] = [];
		for (const { usage } of samples) {
			if (!usage) return;
			const counter = read(usage);
			if (typeof counter !== "number" && typeof counter !== "bigint") return;
			const value = Number(counter);
			if (!Number.isFinite(value) || value < 0) return;
			values.push(value);
		}
		parts.push(`${label} ${(median(values.sort(ascending)) / scale).toFixed(2)}${unit}`);
	}
	resource("CPU", u => u.cpuTime?.total, "ms", 1000);
	resource("peak RSS", u => (u.maxRSS > 0 ? u.maxRSS : undefined), "MiB", 1048576);
	resource("IO in", u => u.ops?.in, "");
	resource("out", u => u.ops?.out, "");
	return parts.join(" · ");
}

/** Distribution-free, two-sided order-statistic interval for the median paired wall change. */
function pairedChange(base: number[], current: number[]): string {
	if (base.some(value => value <= 0)) return "wall change unavailable";
	const changes = current.map((value, i) => 100 * (value / base[i] - 1)).sort(ascending);
	const n = changes.length;
	let mass = 2 ** -n;
	let tail = 0;
	let k = 0;
	while (tail + mass <= 0.025) {
		tail += mass;
		mass *= (n - k) / (k + 1);
		k++;
	}
	const interval =
		k === 0
			? "95% CI unavailable (<6 rounds)"
			: `95% CI [${changes[k - 1].toFixed(2)}, ${changes[n - k].toFixed(2)}]%`;
	return `paired median wall change ${median(changes).toFixed(2)}%, ${interval}`;
}

export async function runBenchmark(
	plan: BenchmarkPlan,
	signal: AbortSignal,
): Promise<{ text: string; failed: boolean }> {
	const { names, cases, samples, warmups, compare } = plan;
	const measurements = names.map((): Sample[] => []);
	const totals = names.map(() => Array<number>(samples).fill(0));
	const fields = ["stdout", "stderr", ...plan.files.map(file => path.relative(plan.cwd, file))];
	const findings: string[] = [];
	let failed = false;
	let mismatches = 0;
	let runs = 0;
	// Keep just one reference per case, including warmups, so a drifting baseline cannot pass.
	for (const [input, variants] of cases.entries()) {
		let reference: Observation | undefined;
		for (let round = 0; round < warmups + samples; round++) {
			const measured = round - warmups;
			const label = `input #${input + 1} ${measured < 0 ? `warmup #${round + 1}` : `sample #${measured + 1}`}`;
			for (let i = 0; i < variants.length; i++) {
				const index = (i + round) % variants.length;
				const observation = await measure(plan, variants[index], signal);
				runs++;
				reference ??= observation;
				if (observation.exit !== "exit 0") {
					failed = true;
					const message = observation.output[1].length ? example(observation.output[1], 0) : "";
					findings.push(`${label} ${names[index]}: ${observation.exit} ${message}`.trimEnd());
				}
				if (observation !== reference) {
					const diff = differences(reference, observation, fields);
					if (diff.length) {
						mismatches++;
						if (mismatches <= 3) findings.push(`${label} ${names[index]} vs ${names[0]}: ${diff.join("; ")}`);
					}
				}
				if (!compare && measured >= 0) {
					measurements[index].push(observation.sample);
					totals[index][measured] += observation.sample.wall;
				}
			}
			if (failed)
				return {
					text: [`Failed run; comparison inconclusive after ${runs} launches.`, ...findings].join("\n"),
					failed,
				};
		}
	}
	throwIfAborted(signal);
	const status = mismatches ? `${mismatches} output mismatches` : `Exact match: exit 0, ${fields.join(", ")}`;
	const lines = [`${status} (${runs} launches)`, ...findings];
	if (!compare) {
		lines.push("Interleaved; resource medians per run, paired wall totals per round across inputs.");
		for (const [i, name] of names.entries()) {
			lines.push(`${name}: ${metrics(measurements[i])}`);
			if (i && !mismatches) lines.push(`  vs ${names[0]}: ${pairedChange(totals[0], totals[i])}`);
		}
	}
	return { text: lines.join("\n"), failed: mismatches > 0 };
}
