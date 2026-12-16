import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import { type AgentTool, type AgentToolResult, validateAgentToolArguments } from "@oh-my-soup/pi-agent-core";
import { digestOutput } from "@oh-my-soup/pi-natives";
import type { BashToolDetails } from "@oh-my-soup/pi-tui/tools/bash";
import { formatDuration, pathIsWithin, sanitizeText, truncate } from "@oh-my-soup/pi-utils";
import { parseCleanseDiagnostics } from "../../cleanse/parsers";
import { beginRewardCheck } from "../../mnemopi/reward-check";
import { localRewards } from "../../mnemopi/reward-owner";
import verifyDescription from "../../prompts/tools/verify.md" with { type: "text" };
import { MAIN_AGENT_ID } from "../../registry/agent-registry";
import { approvalRestrictions, resolveApproval, resolveApprovalFromContext } from "../approval";
import { approvalDirectoryKey } from "../approval-cache";
import { approvalTreeSearchKey } from "../approval-targets";
import type { ToolSession } from "../index";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { type Check, planChecks } from "./checks";
import { classifyRewardCommand, rewardCommandPassed } from "./command-outcome";
import { readDigestArtifact } from "./digest-artifacts";
import {
	getEvidenceScope,
	isLocalVerification,
	readVerification,
	type VerificationEvidence,
	writeVerification,
} from "./evidence";
import { type SourceGraph, sourceGraph } from "./graph";
import { hasExecutedTests } from "./test-outcome";

const verifySchema = type({
	"target?": "string",
	"file?": "string",
	"paths?": "string[]",
	"commands?": "string[]",
	"gate?": "boolean",
	"plan?": "boolean",
	"baseline?": "boolean",
	"reuse?": "boolean",
	"timeout?": type("number.integer >= 1").describe("Seconds per command; defaults to bash's timeout"),
});

interface Failure {
	key: string;
	checks: number[];
	text: string;
	code?: string;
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
const MAX_DIGEST_BYTES = 8 * 1024 * 1024;
const ZERO_TESTS =
	/(?:\b(?:no (?:matching )?tests? (?:files? )?(?:found|ran|collected)|0 tests?(?: ran)?|collected 0 items|0 pass(?:ed)?|skipping test:rs)\b|# tests 0\b)/i;
const RAN_TESTS = /\b(?:[1-9]\d* (?:pass|fail)(?:ed)?|(?:running|ran) [1-9]\d* tests?)\b/i;

/** Only structured Bash metadata can identify an original. Command text can spoof a footer. */
async function captureOutput(session: ToolSession, output: string, details: BashToolDetails, signal?: AbortSignal) {
	const { meta, spotlight } = details;
	const columns = meta?.limits?.columnTruncated;
	const id = meta?.minimized?.artifactId ?? meta?.truncation?.artifactId ?? columns?.artifactId;
	if (!meta?.artifactError && !meta?.truncation?.artifactElidedBytes && !columns?.artifactElidedBytes) {
		if (id) {
			try {
				const raw = await readDigestArtifact(session, `artifact://${id}`, signal);
				return { raw, id, intact: true };
			} catch {
				throwIfAborted(signal);
			}
		} else if (!meta?.truncation && !columns && !meta?.minimized && !spotlight?.savedTokens) {
			return { raw: output, id, intact: true };
		}
	}
	return { raw: output, id, intact: false };
}

/** Optional presentation only. Never pass a digest to the parser or replace evidence without a replay source. */
async function summarizeFailure(session: ToolSession, raw: string, id?: string, signal?: AbortSignal) {
	if (!id && !session.allocateOutputArtifact) return;
	if (raw.length < 2048 && !/^(?:[^\n]*\n){8}/.test(raw)) return;
	if (Buffer.byteLength(raw) > MAX_DIGEST_BYTES) return;
	try {
		const digest = await digestOutput({ text: raw, mode: "auto", budget: 300, signal });
		if (!digest.text || digest.text.length >= raw.length) return;
		if (!id) {
			const artifact = await session.allocateOutputArtifact?.("verify");
			if (!artifact?.id || !artifact.path) return;
			await Bun.write(artifact.path, raw);
			id = artifact.id;
		}
		return { id, text: digest.text };
	} catch {
		throwIfAborted(signal);
		// Keep the original diagnostic report when storage or summarization is unavailable.
	}
}

function bashArguments(session: ToolSession, check: Check, timeout?: number) {
	const cwd = path.resolve(session.cwd, check.cwd);
	if (!pathIsWithin(session.cwd, cwd)) throw new ToolError(`Check outside workspace: ${check.cwd}`);
	return { command: check.command, cwd, raw: true, ...(timeout === undefined ? {} : { timeout }) };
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
	const id = `verify-${crypto.randomUUID()}`;
	const args = validateAgentToolArguments(
		bash,
		{
			type: "toolCall",
			name: "bash",
			id,
			arguments: bashArguments(session, check, timeout),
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
	function add(identity: string, label: string, location = check.cwd, code?: string): void {
		reported = true;
		const key = `${Bun.hash(identity)}`;
		const exact = `${key}:${location}`;
		const match = failures.get(exact);
		if (!match) failures.set(exact, { key, text: truncate(label, 220), checks: [index], code });
		else if (match.checks.at(-1) !== index) match.checks.push(index);
	}
	for (const diagnostic of diagnostics) {
		if (diagnostic.severity !== "error" && check.kind !== "lint" && check.kind !== "format") continue;
		const { file, line, column, code, message } = diagnostic;
		const location = [file, line, column].filter(Boolean).join(":");
		add(JSON.stringify([file, code, message]), [location, code, message].filter(Boolean).join(" "), location, code);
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

/** Never publish arbitrary command output, even for a discovered package script. */
function sharedDiagnostic({ checks, code, text }: Failure): string {
	const label = code && /^[A-Z]{1,5}\d{1,6}$/.test(code) ? `${code} ` : "";
	return `#${checks.join(",#")} ${label}sha256:${Bun.SHA256.hash(text, "hex")}`;
}

/** A historical result cannot substitute for an approval, a live client terminal or an explicit command. */
function sharedSelection(
	session: ToolSession,
	params: typeof verifySchema.infer,
	checks: Check[],
	roots: string[],
): string | undefined {
	if (params.commands || !checks.length || !roots.length || roots.length > 128) return;
	const scope = getEvidenceScope(session);
	if (!scope || session.getClientBridge?.()) return;
	const bash = session.getToolForEvalBridge?.("bash");
	if (!bash || bash.name !== "bash") return;
	const context = session.getToolContext?.();
	const { approvalMode, userPolicies } = resolveApprovalFromContext({
		settings: session.settings,
		autoApprove: context?.autoApprove,
	});
	const restrictions = approvalRestrictions(session.settings, session.cwd);
	for (const check of checks) {
		const args = bashArguments(session, check, params.timeout);
		const approval = resolveApproval(bash, args, approvalMode, userPolicies, undefined, restrictions, context);
		if (approval.policy !== "allow") return;
	}
	return selectionHash(session, params, checks, roots, scope);
}

function selectionHash(
	session: ToolSession,
	params: typeof verifySchema.infer,
	checks: Check[],
	roots: string[],
	scope?: string,
): string {
	return Bun.SHA256.hash(
		JSON.stringify([
			scope,
			session.cwd,
			roots,
			checks,
			!!params.gate,
			params.timeout,
			session.settings.getShellConfig(),
		]),
		"hex",
	);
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
		const { cwd } = session;
		const owner = session.getAgentId?.() ?? MAIN_AGENT_ID;
		const sessionId = session.getSessionId?.();
		const discover = async (graph: SourceGraph) => {
			const plan = await planChecks(session, graph, params, signal, this.options.offlinePlan);
			const shared =
				graph.revisionIncomplete || plan.gaps.length || plan.missing
					? undefined
					: sharedSelection(session, params, plan.checks, plan.roots);
			return { plan, shared };
		};
		let graph = await sourceGraph(session, signal);
		let { plan, shared } = await discover(graph);
		const allowReuse = params.reuse && !params.gate && !params.baseline;
		let historical: VerificationEvidence | undefined;
		if (shared && (params.plan || allowReuse)) {
			const prior = await readVerification(session, graph.revision);
			throwIfAborted(signal);
			if (prior?.revision === graph.revision && prior.selection === shared) {
				// Re-discover after the asynchronous lookup: another agent may have changed the plan or inputs.
				graph = await sourceGraph(session, signal);
				({ plan, shared } = await discover(graph));
				if (prior.revision === graph.revision && prior.selection === shared) {
					const latest = await readVerification(session, graph.revision);
					throwIfAborted(signal);
					if (latest?.revision === graph.revision && latest.selection === shared) historical = latest;
				}
			}
		}
		const { checks, roots, gaps, missing } = plan;
		const reused = !params.plan && allowReuse && historical?.passed && isLocalVerification(historical);
		const run = !params.plan && !reused && checks.length > 0;
		const scope = roots.length ? `${roots.length} files: ${truncate(roots.slice(0, 4).join(", "), 180)}` : "";
		const mode = params.gate ? (params.plan ? "gate plan" : "gate") : run ? "verify" : reused ? "history" : "plan";
		const lines = [`${mode} @${graph.revision} ${scope}`.trimEnd()];
		if (historical && (params.plan || reused)) {
			const status = historical.passed ? "passed" : `failed (${historical.diagnostics.length} diagnostics)`;
			lines.push(
				`Historical verification: ${historical.agent} ${status} at ${new Date(historical.at).toISOString()}.`,
			);
			if (reused) lines.push("Reused by request; nothing ran. Not a fresh result, gate or baseline.");
		}
		const findings = new Map<string, Failure>();
		const digests: string[] = [];
		let complete = run && !missing && !gaps.length;
		let failed = false;
		let missingGate = missing;
		// Snapshot predictions before any command. A baseline can establish the
		// starting failure for a later edit, but never earns credit itself.
		function beginReward() {
			if (
				!complete ||
				signal?.aborted ||
				graph.revisionIncomplete ||
				params.commands ||
				owner !== MAIN_AGENT_ID ||
				!sessionId ||
				roots.length !== 1 ||
				!checks.some(check => check.kind === "test")
			) {
				return;
			}
			const source = graph.files.get(roots[0]!);
			if (!source || source.test || /\.(?:json|toml)$/.test(source.path)) return;
			try {
				const rewards = localRewards(session, sessionId, cwd);
				if (!rewards) return;
				// Artifact scopes differ between sessions. A fresh session must not
				// turn the same source and check plan into another training example.
				const key = selectionHash(session, params, checks, roots);
				const settle = params.baseline ? undefined : rewards.begin(source.path, source.text, graph.revision, key);
				return {
					key,
					async finish(passed: boolean) {
						try {
							if (signal?.aborted || localRewards(session, sessionId, cwd) !== rewards) return;
							await settle?.(passed);
							if (!passed) rewards.observeFailure(source.path, source.text, key, !!params.baseline);
						} catch {
							// Optional learning must never change the verification result.
						}
					},
				};
			} catch {
				return;
			}
		}
		let reward = beginReward();
		for (const [i, check] of checks.entries()) {
			const index = i + 1;
			const label = `#${index} ${check.kind} [${check.cwd}] ${check.command}`;
			if (!run) {
				lines.push(label);
				continue;
			}
			// An incomplete graph cannot certify a gate. Its individual checks can still
			// supply scoped evidence, never a reused result or a baseline.
			const command =
				!reward && !params.baseline && classifyRewardCommand(check.command, path.resolve(cwd, check.cwd));
			const finish = command && (await beginRewardCheck(session, command, signal));
			const start = performance.now();
			const result = await executeCheck(session, check, params.timeout, signal);
			const { exitCode: code, timedOut, wallTimeMs } = result.details;
			const duration = formatDuration(wallTimeMs ?? performance.now() - start);
			const status = timedOut ? "timeout" : code === undefined ? "no exit status" : `exit ${code}`;
			const { raw, id, intact } = await captureOutput(session, result.output, result.details, signal);
			const digest =
				intact && (timedOut || code !== 0 || result.failed)
					? await summarizeFailure(session, raw, id, signal)
					: undefined;
			const artifact = digest?.id ?? id;
			const link = artifact ? `; artifact://${artifact}` : "";
			lines.push(`${truncate(label, 320)}: ${status} (${duration})${link}`);
			if (digest) digests.push(`#${index} digest (raw: artifact://${digest.id}):\n${digest.text}`);
			const output = sanitizeText(raw.slice(0, MAX_CAPTURE));
			if (
				finish &&
				intact &&
				id === undefined &&
				raw.length <= MAX_CAPTURE &&
				code !== undefined &&
				!timedOut &&
				result.failed === (code !== 0) &&
				result.details.cwd === path.resolve(cwd, check.cwd) &&
				(!result.details.async || result.details.async.state === (result.failed ? "failed" : "completed"))
			) {
				const verdict = rewardCommandPassed(check.command, output, code);
				if (verdict !== undefined) await finish(verdict);
			}
			if (!intact || raw.length > MAX_CAPTURE) {
				gaps.unshift(`#${index} output shortened${link}`);
				complete = false;
			}
			if (timedOut || code === undefined || (code === 0 && result.failed)) {
				complete = false;
				gaps.unshift(`#${index} ${status}: ${output.trim().slice(-240)}`);
			} else if (code !== 0 || result.failed) {
				failed = true;
				collectFailures(findings, check, index, session.cwd, output);
				if (code === 126 || code === 127) {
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
			// Even a replayable artifact is mutable. Only use intact live output
			// and abstain on non-test failures (e.g. a broken type checker).
			if (
				reward &&
				(!complete ||
					id !== undefined ||
					code === undefined ||
					result.failed !== (code !== 0) ||
					result.details.cwd !== path.resolve(cwd, check.cwd) ||
					(result.details.async && result.details.async.state !== (result.failed ? "failed" : "completed")) ||
					(check.kind === "test" ? !hasExecutedTests(check.command, output, code) : code !== 0))
			) {
				reward = undefined;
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
			if (complete && shared && (await discover(after)).shared !== shared) {
				gaps.unshift("Verification inputs, selected checks or permissions changed during execution");
				complete = false;
			}
			// Sessions without a shareable artifact scope still need rediscovery.
			// This check is learning-only: it cannot change a gate or cache entry.
			if (complete && reward && !shared) {
				try {
					const next = await planChecks(session, after, params, signal);
					if (
						next.missing ||
						next.gaps.length ||
						selectionHash(session, params, next.checks, next.roots) !== reward.key
					) {
						reward = undefined;
					}
				} catch {
					reward = undefined;
				}
			}
			if ((session.getAgentId?.() ?? MAIN_AGENT_ID) !== owner || session.getSessionId?.() !== sessionId) {
				gaps.unshift("Verification owner changed during execution");
				complete = false;
			}
		}
		throwIfAborted(signal);
		const selection = JSON.stringify([session.cwd, sessionId, owner, !!params.gate, checks]);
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
			if (shared) {
				await writeVerification(session, {
					revision: graph.revision,
					selection: shared,
					paths: roots,
					agent: owner,
					at: Date.now(),
					passed: !failed,
					diagnostics: failures.map(sharedDiagnostic),
				});
			}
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
		if (digests.length && report.length < 5800) {
			const preview = sanitizeText(digests.join("\n"));
			if (preview.length > 5999 - report.length) reward = undefined;
			report += `\n${truncate(preview, 5999 - report.length, "\n[digest preview truncated]")}`;
		}
		if (complete) await reward?.finish(!failed);
		return toolResult()
			.text(report)
			.error(failed || (!params.plan && !reused && !complete))
			.done();
	}
}
