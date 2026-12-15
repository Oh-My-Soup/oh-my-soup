import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import { type AgentTool, type AgentToolResult, validateAgentToolArguments } from "@oh-my-soup/pi-agent-core";
import type { BashToolDetails } from "@oh-my-soup/pi-tui/tools/bash";
import { formatDuration, pathIsWithin, sanitizeText, truncate } from "@oh-my-soup/pi-utils";
import { parseCleanseDiagnostics } from "../../cleanse/parsers";
import verifyDescription from "../../prompts/tools/verify.md" with { type: "text" };
import { approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import type { ToolSession } from "../index";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { type Check, planChecks } from "./checks";
import { sourceGraph } from "./graph";

const verifySchema = type({
	"target?": "string",
	"file?": "string",
	"paths?": "string[]",
	"commands?": "string[]",
	"gate?": "boolean",
	"plan?": "boolean",
	"baseline?": "boolean",
	"timeout?": type("number.integer >= 1").describe("Seconds per command; defaults to bash's timeout"),
});

interface Failure {
	key: string;
	checks: number[];
	text: string;
}

interface Run {
	callId: string;
	selection: string;
	revision: string;
	baseline: boolean;
	failures: Failure[];
	report: string;
}

const MAX_HISTORY = 12;
const MAX_FAILURES = 32;
const MAX_CAPTURE = 64 * 1024;
const ZERO_TESTS =
	/(?:\b(?:no (?:matching )?tests? (?:files? )?(?:found|ran|collected)|0 tests?(?: ran)?|collected 0 items|0 pass(?:ed)?|skipping test:rs)\b|# tests 0\b)/i;
const RAN_TESTS = /\b(?:[1-9]\d* (?:pass|fail)(?:ed)?|(?:running|ran) [1-9]\d* tests?)\b/i;

/** A lossy summary cannot establish that failures disappeared. Recover a small original if available. */
async function originalOutput(session: ToolSession, id: string): Promise<string | undefined> {
	const memory = session.sessionManager?.getArtifactContent?.(id);
	if (memory != null) return memory.length <= MAX_CAPTURE ? memory : undefined;
	try {
		const file = await session.getArtifactManager?.()?.getPath(id);
		if (!file) return undefined;
		const blob = Bun.file(file);
		if (blob.size <= MAX_CAPTURE) return await blob.text();
	} catch {
		// The artifact was evicted or inaccessible. The caller reports the gap.
	}
	return undefined;
}

/** A bridge lookup is mandatory: ordinary enabled-tool, bash policy and ACP gates apply to every command. */
export async function executeCheck(
	session: ToolSession,
	check: Check,
	timeout: number | undefined,
	signal?: AbortSignal,
): Promise<{ output: string; details: BashToolDetails; failed: boolean }> {
	throwIfAborted(signal);
	if (session.getPlanModeState?.()?.enabled) throw new ToolError("Plan mode permits only verify with plan:true.");
	const bash = session.getToolForEvalBridge?.("bash");
	if (!bash || bash.name !== "bash") throw new ToolError("Verification requires bash enabled in this session.");
	const cwd = path.resolve(session.cwd, check.cwd);
	if (!pathIsWithin(session.cwd, cwd)) throw new ToolError(`Check outside workspace: ${check.cwd}`);
	const id = `verify-${crypto.randomUUID()}`;
	const args = validateAgentToolArguments(
		bash,
		{
			type: "toolCall",
			name: "bash",
			id,
			arguments: { command: check.command, cwd, ...(timeout === undefined ? {} : { timeout }) },
		},
		"payload",
	);
	const result: AgentToolResult<BashToolDetails> = await bash.execute(
		id,
		args,
		signal,
		undefined,
		session.getToolContext?.(),
	);
	const details = result.details ?? {};
	if (details.async?.state === "running") {
		// Bash can promote a foreground call. Consume just that job, not an unrelated wait result.
		const manager = session.asyncJobManager;
		const { jobId } = details.async;
		const job = manager?.getJob(jobId);
		const ownerId = session.getAgentId?.() ?? undefined;
		if (!manager || !job || job.type !== "bash" || job.ownerId !== ownerId) {
			throw new ToolError(`No completion available for background check ${jobId}.`);
		}
		const cancel = () => manager.cancel(jobId, { ownerId });
		manager.watchJobs([jobId]);
		signal?.addEventListener("abort", cancel, { once: true });
		try {
			if (signal?.aborted) cancel();
			await job.promise;
			throwIfAborted(signal);
			manager.consumeJobResults([jobId]);
			if (job.status === "cancelled") throw new ToolError(`Check ${jobId} cancelled.`);
			return {
				output: job.resultText ?? job.errorText ?? "",
				details: job.latestDetails ?? {},
				failed: job.status !== "completed",
			};
		} finally {
			signal?.removeEventListener("abort", cancel);
			manager.unwatchJobs([jobId]);
		}
	}
	throwIfAborted(signal);
	return {
		output: result.content
			.filter(block => block.type === "text")
			.map(block => block.text)
			.join("\n"),
		details,
		failed: result.isError === true,
	};
}

/** Merge identical locations across checks; only the cross-revision fingerprint ignores moving lines. */
function collectFailures(
	failures: Map<string, Failure>,
	check: Check,
	index: number,
	cwd: string,
	output: string,
): void {
	if (failures.size > MAX_FAILURES) return;
	const input = {
		checker: check.command,
		projectCwd: cwd,
		checkerCwd: path.resolve(cwd, check.cwd),
		stdout: output,
		stderr: "",
	};
	const kind =
		check.parser ??
		(/\b(?:cargo test|test:rs)\b/.test(check.command)
			? "rust-test"
			: /\bruff\b/.test(check.command)
				? "ruff"
				: "generic");
	let diagnostics = parseCleanseDiagnostics(kind, input);
	if (kind !== "generic" && !diagnostics.length) diagnostics = parseCleanseDiagnostics("generic", input);
	let reported = false;
	function add(identity: string, label: string, location = check.cwd): void {
		reported = true;
		const key = `${Bun.hash(identity)}`;
		const exact = `${key}:${location}`;
		const match = failures.get(exact);
		if (!match) failures.set(exact, { key, text: truncate(label, 220), checks: [index] });
		else if (match.checks.at(-1) !== index) match.checks.push(index);
	}
	for (const diagnostic of diagnostics) {
		if (diagnostic.severity !== "error" && check.kind !== "lint" && check.kind !== "format") continue;
		const { file, line, column, code, message } = diagnostic;
		const location = [file, line, column].filter(Boolean).join(":");
		add(JSON.stringify([file, code, message]), [location, code, message].filter(Boolean).join(" "), location);
		if (failures.size > MAX_FAILURES) return;
	}
	// The generic compiler parser doesn't recognize Bun, pytest, Jest or node:test failure names.
	let reason = "";
	for (const raw of output.split("\n")) {
		const line = raw.trim();
		if (!line || /^\[(?:exit code|wall time|command exited)/i.test(line)) continue;
		if (/^(?:\(fail\)|FAILED|FAIL|not ok \d+|✖|×)\s+/.test(line)) {
			const name = line.replace(/\s+\[\d+(?:\.\d+)?(?:ms|s)\]$/, "");
			add(`${check.cwd}:${name}`, name);
			if (failures.size > MAX_FAILURES) break;
		} else if (!reason || /(?:error|exception|panic|failed)\b/i.test(line)) {
			reason = line;
		}
	}
	if (!reported) add(`${check.cwd}:${reason || index}`, reason || "Nonzero exit without diagnostics");
}

function renderFailure(item: Failure): string {
	return `#${item.checks.join(",#")} ${item.text}`;
}

function comparison(previous: Run, failures: Failure[]): string[] {
	const resolved = previous.failures.slice();
	const added: Failure[] = [];
	let recurring = 0;
	for (const failure of failures) {
		const found = resolved.findIndex(item => item.key === failure.key);
		if (found === -1) added.push(failure);
		else {
			resolved.splice(found, 1);
			recurring++;
		}
	}
	return [
		`vs ${previous.baseline ? "baseline" : "previous"} ${previous.revision}: ${added.length} new, ${recurring} recurring, ${resolved.length} resolved`,
		...added.map(item => `new ${renderFailure(item)}`),
		...resolved.map(item => `resolved ${renderFailure(item)}`),
	];
}

export class VerifyTool implements AgentTool<typeof verifySchema> {
	readonly name = "verify";
	readonly label = "Verify";
	readonly loadMode = "discoverable";
	readonly summary = "Plan or run affected tests and checks, gate edits, compare visible failures";
	readonly description = verifyDescription.trim();
	readonly parameters = verifySchema;
	readonly strict = true;
	readonly approval = "exec" as const;
	readonly approvalCacheTargets = () => [approvalTreeSearchKey(approvalDirectoryKey(this.session.cwd))];
	#history: Run[] = [];

	constructor(
		readonly session: ToolSession,
		readonly options: { offlinePlan?: boolean } = {},
	) {}

	#previous(selection: string): Run | undefined {
		const messages = this.session.getContextMessages?.() ?? [];
		// A journal entry or a retained call ID alone is not proof the report survived compaction.
		this.#history = this.#history.filter(run =>
			messages.some(
				message =>
					message.role === "toolResult" &&
					message.toolCallId === run.callId &&
					message.prunedAt === undefined &&
					message.content.some(block => block.type === "text" && block.text.includes(run.report)),
			),
		);
		const matches = this.#history.filter(run => run.selection === selection);
		return matches.findLast(run => run.baseline) ?? matches.at(-1);
	}

	async execute(callId: string, params: typeof verifySchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		if (params.plan && params.baseline) throw new ToolError("A baseline requires execution, not plan:true.");
		const { session } = this;
		if (!params.plan && (this.options.offlinePlan || session.getPlanModeState?.()?.enabled)) {
			throw new ToolError("Plan mode permits only verify with plan:true.");
		}
		const graph = await sourceGraph(session, signal);
		const { checks, roots, gaps, missing } = await planChecks(
			session,
			graph,
			params,
			signal,
			this.options.offlinePlan,
		);
		const run = !params.plan && checks.length > 0;
		const scope = roots.length ? `${roots.length} files: ${truncate(roots.slice(0, 4).join(", "), 180)}` : "";
		const mode = params.gate ? (params.plan ? "gate plan" : "gate") : run ? "verify" : "plan";
		const lines = [`${mode} @${graph.revision} ${scope}`.trimEnd()];
		const findings = new Map<string, Failure>();
		let complete = run && !missing;
		let failed = false;
		let missingGate = missing;
		for (const [i, check] of checks.entries()) {
			const index = i + 1;
			const label = `#${index} ${check.kind} [${check.cwd}] ${check.command}`;
			if (!run) {
				lines.push(label);
				continue;
			}
			const start = performance.now();
			const result = await executeCheck(session, check, params.timeout, signal);
			const { exitCode, timedOut, wallTimeMs, meta, spotlight } = result.details;
			const duration = formatDuration(wallTimeMs ?? performance.now() - start);
			const code = exitCode ?? (result.failed || timedOut ? undefined : 0);
			const status = timedOut ? "timeout" : code === undefined ? "no exit status" : `exit ${code}`;
			lines.push(`${truncate(label, 320)}: ${status} (${duration})`);
			const artifact = meta?.minimized?.artifactId ?? meta?.truncation?.artifactId;
			const original =
				artifact && !meta?.truncation?.artifactElidedBytes ? await originalOutput(session, artifact) : undefined;
			const output = sanitizeText(original ?? result.output.slice(0, MAX_CAPTURE));
			if (
				original === undefined &&
				(result.output.length > MAX_CAPTURE ||
					meta?.truncation ||
					meta?.artifactError ||
					meta?.minimized ||
					spotlight?.savedTokens)
			) {
				gaps.unshift(`#${index} output shortened${artifact ? `; artifact://${artifact}` : ""}`);
				complete = false;
			}
			if (timedOut || code === undefined) {
				complete = false;
				gaps.unshift(`#${index} ${status}: ${output.trim().slice(-240)}`);
			} else if (code !== 0 || result.failed) {
				failed = true;
				collectFailures(findings, check, index, session.cwd, output);
				if (params.gate && (code === 126 || code === 127)) {
					gaps.unshift(`#${index} runner unavailable`);
					missingGate = true;
					complete = false;
				}
			}
			if (ZERO_TESTS.test(output) && !RAN_TESTS.test(output)) {
				if (params.gate) missingGate = true;
				gaps.unshift(`#${index} no tests ran`);
				complete = false;
			}
		}
		if (!checks.length) lines.push("No checks selected; nothing ran.");
		const failures = [...findings.values()];
		if (failures.length > MAX_FAILURES) {
			gaps.unshift(`Diagnostics truncated to ${MAX_FAILURES}`);
			failures.length = MAX_FAILURES;
			complete = false;
		}
		if (run) {
			const after = await sourceGraph(session, signal);
			if (graph.revisionIncomplete || after.revisionIncomplete) {
				gaps.unshift("Incomplete workspace revision; cannot rule out source changes");
				complete = false;
			}
			if (graph.revision !== after.revision) {
				lines.push(`STALE: sources changed during verification → ${after.revision}`);
				complete = false;
			}
		}
		throwIfAborted(signal);
		const selection = JSON.stringify([session.cwd, session.getSessionId?.(), !!params.gate, checks]);
		const previous = complete && !params.baseline ? this.#previous(selection) : undefined;
		if (gaps.length) {
			const preview = gaps
				.slice(0, 6)
				.map(gap => truncate(gap, 160))
				.join("; ");
			const summary = `${preview}${gaps.length > 6 ? `; +${gaps.length - 6}` : ""}`;
			if (params.gate) lines.splice(1, 0, `${missingGate ? "MISSING GATES" : "Gaps"}: ${summary}`);
			else lines.push(`Gaps: ${summary}`);
		}
		if (previous) lines.push(...comparison(previous, failures));
		else if (run) {
			if (!complete) lines.push("Incomplete; no comparison or baseline.");
			else lines.push(params.baseline ? "Baseline recorded." : "No visible matching baseline.");
			lines.push(...failures.map(renderFailure));
		}
		const fullReport = sanitizeText(lines.join("\n"));
		let report = truncate(fullReport, params.plan ? 18_000 : 6_000, "\n[report truncated]");
		if (complete && report !== fullReport) {
			// The model cannot compare evidence clipped out of the tool result.
			complete = false;
			report = `${report.replace("\nBaseline recorded.", "")}\nIncomplete; no baseline retained.`;
		}
		if (complete) {
			this.#history.push({
				callId,
				selection,
				revision: graph.revision,
				baseline: !!params.baseline,
				failures,
				report,
			});
			if (this.#history.length > MAX_HISTORY) this.#history.shift();
		}
		return toolResult()
			.text(report)
			.error(failed || (!params.plan && !complete))
			.done();
	}
}
