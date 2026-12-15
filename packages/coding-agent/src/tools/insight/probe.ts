import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { countTokens } from "@oh-my-soup/pi-natives";
import { TempDir } from "@oh-my-soup/pi-utils";
import probeDescription from "../../prompts/tools/probe.md" with { type: "text" };
import { writeArtifact } from "../../session/artifacts";
import type { ToolSession } from "..";
import { throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { ProbeSession } from "./probe-session";

const MAX_STEPS = 24;
const MAX_OUTPUT_BYTES = 4 * 1024 * 1024;
const strings = type("string").or(type("string[]").atMostLength(16));
const expectation = type({
	"+": "reject",
	"contains?": strings,
	"absent?": strings,
	"error?": "boolean",
	"maxTokens?": "number.integer >= 0",
});
const stepSchema = type({
	"+": "reject",
	tool: type("1 <= string <= 32").matching(/^(?:xd:\/\/)?[a-z][a-z0-9_]*$/),
	args: { "[string]": "unknown" },
	"expect?": expectation,
})
	.or({ "+": "reject", edit: "string", content: "string" })
	.or({ "+": "reject", compact: "true" })
	.or({ "+": "reject", reset: "true" });
const probeSchema = type({
	"files?": { "[string]": "string" },
	steps: stepSchema.array().atLeastLength(1).atMostLength(MAX_STEPS),
});

function failures(text: string, error: boolean, tokens: number, expect: typeof expectation.infer = {}): string[] {
	const problems: string[] = [];
	if (error !== (expect.error ?? false)) problems.push(error ? "unexpected error" : "expected error");
	for (const kind of ["contains", "absent"] as const) {
		const value = expect[kind];
		if (value === undefined) continue;
		const needles = typeof value === "string" ? [value] : value;
		const index = needles.findIndex(needle => text.includes(needle) !== (kind === "contains"));
		if (index !== -1) problems.push(`${kind}[${index}]`);
	}
	if (expect.maxTokens !== undefined && tokens > expect.maxTokens) problems.push(`over ${expect.maxTokens}t`);
	return problems;
}

export class ProbeTool implements AgentTool<typeof probeSchema> {
	readonly name = "probe";
	readonly label = "Probe";
	readonly loadMode = "discoverable";
	readonly approval = "exec" as const;
	readonly summary = "Replay mounted tools on disposable fixtures; assert text, errors and output token limits";
	readonly description = probeDescription.trim();
	readonly parameters = probeSchema;
	readonly strict = true;

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof probeSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		if (this.session.getPlanModeState?.()?.enabled) throw new ToolError("Probe is unavailable in plan mode.");
		const { files = {}, steps } = params;
		const input = JSON.stringify(params);
		if (
			!steps.length ||
			steps.length > MAX_STEPS ||
			Object.keys(files).length > 48 ||
			Buffer.byteLength(input) > 256 * 1024
		) {
			throw new ToolError(`Probe accepts 1–${MAX_STEPS} steps, up to 48 initial files and 256 KiB of JSON.`);
		}
		const timeout = AbortSignal.timeout(30_000);
		const bounded = signal ? AbortSignal.any([signal, timeout]) : timeout;
		const dir = await TempDir.create("@oms-probe-");
		const transcript = [input];
		const rows: string[] = [];
		let outputBytes = 0;
		let total = 0;
		let failed = 0;
		try {
			const fixture = new ProbeSession(dir.absolute(), this.session);
			for (const [file, content] of Object.entries(files)) await fixture.write(file, content, bounded);
			for (const [index, step] of steps.entries()) {
				throwIfAborted(bounded);
				const id = String(index + 1);
				if ("edit" in step) {
					await fixture.write(step.edit, step.content, bounded);
					rows.push(`${id} edit 0t`);
				} else if ("compact" in step) {
					const now = Date.now();
					for (const message of fixture.messages) message.prunedAt ??= now;
					rows.push(`${id} compact 0t`);
				} else if ("reset" in step) {
					fixture.messages.length = 0;
					rows.push(`${id} reset 0t`);
				} else {
					const result = await fixture.call(id, step.tool, step.args, bounded);
					throwIfAborted(bounded);
					const text = result.content
						.filter(block => block.type === "text")
						.map(block => block.text)
						.join("\n");
					outputBytes += Buffer.byteLength(text);
					if (outputBytes > MAX_OUTPUT_BYTES) {
						failed++;
						rows.push(`${id} FAIL: output exceeds 4 MiB; stopped`);
						transcript.push(rows.at(-1)!);
						break;
					}
					const tokens = countTokens(text);
					total += tokens;
					const error = result.isError === true;
					const problems = failures(text, error, tokens, step.expect);
					if (problems.length) failed++;
					const status = problems.length ? `FAIL: ${problems.join(", ")}` : error ? "expected error" : "ok";
					const row = `${id} ${step.tool} ${tokens}t ${status}`;
					rows.push(row);
					transcript.push(row, text);
				}
			}
		} finally {
			await dir.remove();
		}
		throwIfAborted(bounded);
		const artifact = await (this.session.allocateOutputArtifact?.(this.name) ??
			this.session.getArtifactManager?.()?.allocatePath(this.name));
		throwIfAborted(bounded);
		if (!artifact?.id || !artifact.path) {
			throw new ToolError("No session artifact storage for the probe transcript.");
		}
		await writeArtifact(artifact.path, transcript.join("\n"));
		throwIfAborted(bounded);
		rows.push(`${total}t total; ${failed} failed; artifact://${artifact.id}`);
		return toolResult()
			.text(rows.join("\n"))
			.error(failed > 0)
			.done();
	}
}
