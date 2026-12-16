import * as fs from "node:fs/promises";
import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { pathIsWithin } from "@oh-my-soup/pi-utils";
import environmentDescription from "../../prompts/tools/environment.md" with { type: "text" };
import type { ToolSession } from "../index";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { discoverToolchain, toolchains } from "./toolchain";

const environmentSchema = type({
	action: type.enumerated("resolve", "inspect"),
	toolchain: type.enumerated(...toolchains),
});

function authorize(session: ToolSession, handle: boolean): void {
	if (session.getPlanModeState?.()?.enabled) throw new ToolError("Environment resolution is disabled in plan mode.");
	const enabled =
		session.getEnabledToolNames?.().includes("environment") ??
		(session.xdev?.mountedNames.has("environment") || session.isToolActive?.("environment"));
	if (
		(session.toolAllowlist && !session.toolAllowlist.includes("environment")) ||
		(session.getToolSources && !session.getToolSources().environment?.startsWith("builtin\0")) ||
		(session.xdev && !session.xdev.builtInNames.has("environment")) ||
		enabled === false ||
		(handle && !enabled)
	) {
		throw new ToolError("The built-in environment tool must be enabled for this session.");
	}
}

/** Re-resolve from fixed host capabilities. No subprocesses or shared, caller-editable handle state. */
export async function resolveToolEnvironment(
	session: ToolSession,
	handle: string,
	signal?: AbortSignal,
): Promise<Record<string, string>> {
	throwIfAborted(signal);
	const name = toolchains.find(candidate => handle === `env://${candidate}`);
	if (!name) throw new ToolError("Expected an environment handle returned by environment resolve.");
	authorize(session, true);
	const { overrides, missing } = await discoverToolchain(name, signal);
	throwIfAborted(signal);
	if (missing.length) throw new ToolError(`${handle} missing: ${missing.join(", ")}`);
	return overrides;
}

async function version(
	name: string,
	executable: string,
	roots: string[],
	env: NodeJS.ProcessEnv,
	signal?: AbortSignal,
): Promise<string | undefined> {
	try {
		const target = await fs.realpath(executable);
		if (roots.some(root => pathIsWithin(root, target) || pathIsWithin(root, executable))) return;
		const timeout = AbortSignal.timeout(2500);
		const stop = signal ? AbortSignal.any([signal, timeout]) : timeout;
		const child = Bun.spawn([executable, name === "cl" || name === "link" || name === "rc" ? "/?" : "--version"], {
			cwd: path.dirname(executable),
			env,
			stdin: "ignore",
			stdout: "pipe",
			stderr: "ignore",
			signal: stop,
			killSignal: "SIGKILL",
		});
		// Never display arbitrary probe output or buffer a compiler's entire help page.
		const reader = child.stdout.getReader();
		const cancel = () => void reader.cancel().catch(() => {});
		stop.addEventListener("abort", cancel, { once: true });
		try {
			const { value } = await reader.read();
			if (value) {
				const output = Buffer.from(value.buffer, value.byteOffset, Math.min(value.length, 1024)).toString();
				return /\b(?:v)?(\d{1,5}(?:\.\d{1,8}){1,4})\b/i.exec(output)?.[1];
			}
		} finally {
			stop.removeEventListener("abort", cancel);
			cancel();
			if (child.exitCode === null) child.kill("SIGKILL");
			await child.exited;
		}
	} catch {
		throwIfAborted(signal);
	}
}

export class EnvironmentTool implements AgentTool<typeof environmentSchema> {
	readonly name = "environment";
	readonly label = "Environment";
	readonly loadMode = "discoverable";
	readonly summary = "Inspect local toolchains and resolve reusable env:// handles for bash and bench";
	readonly description = environmentDescription.trim();
	readonly parameters = environmentSchema;
	readonly strict = true;
	readonly approval = "exec" as const;

	constructor(readonly session: ToolSession) {}

	async execute(_id: string, params: typeof environmentSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		const { session } = this;
		authorize(session, false);
		const { toolchain, action } = params;
		if (!toolchains.includes(toolchain)) throw new ToolError("Unsupported toolchain.");
		const { tools, missing, overrides } = await discoverToolchain(toolchain, signal);
		const lines = [`${toolchain} (${process.platform}-${process.arch})`];
		if (toolchain === "rust" || toolchain === "rust-msvc") {
			lines.push("Rust versions reflect host defaults, not workspace overrides.");
		}
		const restricted = session.restrictToolNames || session.toolAllowlist || session.lspReadOnly;
		const roots = [session.cwd, ...(session.additionalDirectories ?? [])];
		if (!restricted && tools.size) {
			for (let index = roots.length - 1; index >= 0; index--) {
				const root = roots[index];
				const resolved = await fs.realpath(root);
				if (resolved !== root) roots.push(resolved);
			}
		}
		const { SystemRoot, HOME, USERPROFILE, RUSTUP_HOME } = process.env;
		const env = { PATH: overrides.PATH, SystemRoot, HOME, USERPROFILE, RUSTUP_HOME, RUSTUP_AUTO_INSTALL: "0" };
		for (const [name, executable] of tools) {
			throwIfAborted(signal);
			const probe = !restricted && name !== "libclang" && !name.startsWith("Windows SDK");
			const number = probe ? await version(name, executable, roots, env, signal) : undefined;
			lines.push(`${name}${number ? ` ${number}` : ""}: ${executable}`);
		}
		throwIfAborted(signal);
		if (restricted) lines.push("Version probes disabled in restricted sessions.");
		if (missing.length) lines.push(`Missing: ${missing.join(", ")}`);
		else if (action === "resolve") lines.push(`env://${toolchain} (${Object.keys(overrides).join(", ")})`);
		return toolResult()
			.text(lines.join("\n"))
			.error(action === "resolve" && missing.length > 0)
			.done();
	}
}
