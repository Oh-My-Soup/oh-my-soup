import * as fs from "node:fs/promises";
import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { pathIsWithin, sanitizeText, whichFresh } from "@oh-my-soup/pi-utils";
import { isCmdShell, isPosixShell, isPowerShell } from "@oh-my-soup/pi-utils/procmgr";
import { $ } from "bun";
import benchDescription from "../../prompts/tools/bench.md" with { type: "text" };
import {
	approvalRestrictions,
	denyError,
	formatApprovalArguments,
	resolveApproval,
	resolveApprovalFromContext,
	restrictedFolderReason,
} from "../approval";
import { BashTool } from "../bash";
import type { ToolSession } from "../index";
import { cfgToolsMaxTimeout } from "../settings";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { clampTimeout } from "../tool-timeouts";
import { authorizeBenchmark, runBenchmark } from "./benchmark";
import { resolveToolEnvironment } from "./environment";

const variant = type({
	"+": "reject",
	name: type("1 <= string <= 48").matching(/^[\w.-]+$/),
	argv: type("string <= 4096").array().atLeastLength(1).atMostLength(64),
});
const benchSchema = type({
	"+": "reject",
	variants: variant.array().atLeastLength(2).atMostLength(6),
	"mode?": "'bench' | 'compare'",
	"inputs?": type("string <= 1024").array().atLeastLength(1).atMostLength(16),
	"seed?": "0 <= number.integer <= 4294967295",
	"files?": type("1 <= string <= 256").array().atMostLength(4),
	"warmups?": "0 <= number.integer <= 5",
	"samples?": "1 <= number.integer <= 32",
	"environment?": type("string <= 64").describe("env:// handle from environment resolve"),
	"timeout?": type("1 <= number.integer <= 300").describe("Total deadline in seconds (default 60)"),
});

const MAX_LAUNCHES = 128;
const MAX_ARGV_BYTES = 16 * 1024;

function requireBash(session: ToolSession): AgentTool {
	if (session.getPlanModeState?.()?.enabled || session.lspReadOnly)
		throw new ToolError("Bench requires execution mode.");
	if (session.getClientBridge?.())
		throw new ToolError("Bench cannot run local processes for a client-managed session.");
	const bash = session.getToolForEvalBridge?.("bash");
	if (
		!bash ||
		bash.name !== "bash" ||
		typeof bash.approval !== "function" ||
		(session.toolAllowlist && !session.toolAllowlist.includes("bash")) ||
		(session.getEnabledToolNames?.().includes("bash") ?? session.isToolActive?.("bash")) === false ||
		(session.xdev && !session.xdev.builtInNames.has("bash"))
	)
		throw new ToolError("Bench requires the built-in bash tool enabled in this session.");
	return bash;
}

function executableName(file: string): string {
	const name = path
		.basename(file)
		.toLowerCase()
		.replace(/\.exe$/, "");
	// Direct argv cannot inherit the embedded shell's Git guard or command rewrites.
	if (
		isPosixShell(name) ||
		isCmdShell(name) ||
		isPowerShell(name) ||
		/\.(?:cmd|bat)$/i.test(file) ||
		/^(?:git(?:-.*)?|jj|fish|csh|tcsh|nu|env|busybox|sudo|xargs|nohup|timeout|nice)$/.test(name)
	)
		throw new ToolError(`Bench requires a direct executable, not a shell, launcher or VCS command: ${file}`);
	return name;
}

function expand(argv: string[], input: string | undefined, seed: number): string[] {
	let bytes = 0;
	return argv.map((arg, index) => {
		let remaining = MAX_ARGV_BYTES - bytes;
		const value = arg.replace(/\{(input|seed)\}/g, (_, key: string) => {
			if (!index) throw new ToolError("The benchmark executable must be fixed.");
			if (key === "input" && input === undefined) throw new ToolError("{input} requires inputs.");
			const replacement = key === "input" ? input! : String(seed);
			// Bound repeated placeholders before replace() constructs an oversized string.
			remaining -= replacement.length;
			if (remaining < 0) throw new ToolError("Expanded argv exceeds 16 KiB.");
			return replacement;
		});
		if (value.includes("\0") || !value.isWellFormed()) throw new ToolError("Invalid benchmark argument.");
		bytes += Buffer.byteLength(value) + 1;
		if (bytes > MAX_ARGV_BYTES) throw new ToolError("Expanded argv exceeds 16 KiB.");
		return value;
	});
}

/** Check both spellings: path qualification or shell quoting must not hide a restricted command. */
async function authorize(
	session: ToolSession,
	bash: AgentTool,
	argv: string[],
	aliases: Set<string>,
	timeout: number,
	environment: string | undefined,
	signal: AbortSignal,
): Promise<void> {
	const ctx = session.getToolContext?.();
	const { approvalMode, userPolicies } = resolveApprovalFromContext({
		settings: session.settings,
		autoApprove: ctx?.autoApprove,
	});
	const restrictions = approvalRestrictions(session.settings, session.cwd);
	// This string is only a policy and approval view. The runner consumes the original argument boundaries.
	const escaped = argv.map(arg => (arg === "" ? "''" : $.escape(arg)));
	const command = escaped.join(" ");
	const input = { command, cwd: session.cwd, timeout, ...(environment ? { environment } : {}) };
	const decision = resolveApproval(bash, input, approvalMode, userPolicies, undefined, restrictions, ctx);
	if (decision.policy === "deny") throw denyError(decision, "bash");
	const views = new Set<string>();
	const rawArgs = argv.length > 1 ? ` ${argv.slice(1).join(" ")}` : "";
	const quotedArgs = command.slice(escaped[0].length);
	for (const alias of aliases) {
		views.add(alias + rawArgs);
		views.add($.escape(alias) + quotedArgs);
	}
	views.delete(command);
	for (const literal of views) {
		const check = resolveApproval(
			bash,
			{ ...input, command: literal },
			approvalMode,
			userPolicies,
			undefined,
			restrictions,
			ctx,
		);
		if (check.policy === "deny") throw denyError(check, "bash");
		if (
			check.policy === "prompt" &&
			check.source !== "mode" &&
			(decision.policy !== "prompt" || (check.override && !decision.override))
		) {
			throw new ToolError(check.reason ?? "Bash requires approval for this executable.");
		}
	}
	await authorizeBenchmark(session, bash, input, decision.policy === "prompt", signal);
}

export class BenchTool implements AgentTool<typeof benchSchema> {
	readonly name = "bench";
	readonly label = "Bench";
	readonly loadMode = "discoverable";
	readonly summary = "Benchmark interleaved argv variants or compare exact outputs across inputs";
	readonly description = benchDescription.trim();
	readonly parameters = benchSchema;
	readonly strict = true;
	readonly concurrency = "exclusive" as const;
	readonly approval = "exec" as const;
	readonly formatApprovalDetails = formatApprovalArguments;
	readonly approvalRestrictionPaths = (args: unknown): string[] => {
		if (!benchSchema.allows(args)) return [];
		return (args.files ?? []).map(file => path.resolve(this.session.cwd, file));
	};

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof benchSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		const { session } = this;
		const bash = requireBash(session);
		if (!(bash instanceof BashTool) && !session.getToolSources?.().bash?.startsWith("builtin\0")) {
			throw new ToolError("Bench requires the built-in Bash authorization bridge.");
		}
		if (!benchSchema.allows(params)) throw new ToolError("Invalid benchmark arguments or limits.");
		const { variants, inputs = [undefined], environment, seed = 0 } = params;
		const compare = params.mode === "compare";
		const samples = params.samples ?? (compare ? 1 : 7);
		const warmups = params.warmups ?? (compare ? 0 : 1);
		if (compare && warmups) throw new ToolError("Compare runs without warmups.");
		if (variants.length * inputs.length * (samples + warmups) > MAX_LAUNCHES) {
			throw new ToolError(`Bench permits at most ${MAX_LAUNCHES} launches across all inputs and variants.`);
		}
		const names = variants.map(item => item.name);
		if (new Set(names).size !== names.length) throw new ToolError("Variant names must be unique.");
		const { cwd } = session;
		const files = (params.files ?? []).map(file => {
			const absolute = path.resolve(cwd, file);
			if (
				path.isAbsolute(file) ||
				/[:\r\n\0]/.test(file) ||
				!pathIsWithin(cwd, absolute, { throughMissing: true })
			) {
				throw new ToolError(`Snapshot must be workspace-relative: ${file}`);
			}
			return absolute;
		});
		const restricted = restrictedFolderReason(this, params, approvalRestrictions(session.settings, cwd));
		if (restricted) throw new ToolError(restricted);
		const { env: inherited, prefix } = session.settings.getShellConfig();
		if (prefix) throw new ToolError("Direct benchmarking cannot honor a configured shell prefix.");
		const timeout = clampTimeout("bash", params.timeout ?? 60, cfgToolsMaxTimeout.get(session.settings));
		const deadline = AbortSignal.timeout(timeout * 1000);
		const bounded = signal ? AbortSignal.any([signal, deadline]) : deadline;
		const sessionId = session.getSessionId?.();
		const revision = session.settings.revision;
		const beforeSpawn = () => {
			if (
				requireBash(session) !== bash ||
				session.getSessionId?.() !== sessionId ||
				session.cwd !== cwd ||
				session.settings.revision !== revision
			) {
				throw new ToolError("Benchmark session or Bash authorization changed.");
			}
		};
		try {
			let env = inherited;
			if (environment !== undefined) {
				const overrides = await resolveToolEnvironment(session, environment, bounded);
				env = { ...inherited, ...overrides };
				if (process.platform === "win32" && overrides.PATH) delete env.Path;
			}
			const cases = inputs.map((): string[][] => []);
			for (const { argv } of variants) {
				const requested = argv[0];
				if (!requested.trim() || /[\0\r\n]|\{(?:input|seed)\}/.test(requested)) {
					throw new ToolError("The benchmark executable must be fixed.");
				}
				const aliases = new Set([requested, executableName(requested)]);
				const executable = whichFresh(requested, { cwd, PATH: env.PATH ?? env.Path });
				if (!executable) throw new ToolError(`Executable not found: ${requested}`);
				const target = await fs.realpath(executable);
				for (const file of [executable, target]) {
					aliases.add(file);
					aliases.add(executableName(file));
				}
				for (const [index, input] of inputs.entries()) {
					const args = expand(argv, input, seed);
					args[0] = executable;
					beforeSpawn();
					await authorize(session, bash, args, aliases, timeout, environment, bounded);
					cases[index].push(args);
				}
			}
			const result = await runBenchmark(
				{ cwd, env, names, cases, samples, warmups, files, compare, beforeSpawn },
				bounded,
			);
			const setup = `${compare ? "compare" : "bench"}: ${names.join(" vs ")} · ${cases.length} inputs × ${samples} samples + ${warmups} warmups/input · seed ${seed}`;
			return toolResult()
				.text(sanitizeText(`${setup}\n${result.text}`))
				.error(result.failed)
				.done();
		} catch (error) {
			throwIfAborted(signal);
			if (deadline.aborted) throw new ToolError(`Bench timed out after ${timeout}s; comparison incomplete.`);
			throw error;
		}
	}
}
