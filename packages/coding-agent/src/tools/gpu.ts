import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult, ToolApprovalDecision } from "@oh-my-soup/pi-agent-core";
import { isRecord } from "@oh-my-soup/pi-utils";
import { gpuClient } from "../gpu/client";
import { type GpuJob, MAX_VALUES } from "../gpu/protocol";
import gpuDescription from "../prompts/tools/gpu.md" with { type: "text" };
import kernelDescription from "../prompts/tools/gpu-kernel.md" with { type: "text" };
import { writeArtifact } from "../session/artifacts";
import type { ToolSession } from ".";
import {
	approvalRestrictions,
	denyError,
	formatApprovalArguments,
	resolveApproval,
	resolveApprovalFromContext,
} from "./approval";
import { toolApprovalScopeToken } from "./approval-scope";
import { cfgGpuEnabled, cfgGpuProgrammable, cfgGpuRequireApproval } from "./settings";
import { throwIfAborted, ToolError } from "./tool-errors";
import { toolResult } from "./tool-result";

const vector = type("number[]").atLeastLength(1).atMostLength(MAX_VALUES);
const device = type
	.enumerated("auto", "cpu", "vulkan")
	.describe("auto (default) permits CPU fallback; vulkan requires GPU");
const gpuSchema = type({
	"+": "reject",
	op: type.enumerated(
		"status",
		"warm",
		"add",
		"sub",
		"mul",
		"div",
		"dot",
		"sum",
		"mean",
		"min",
		"max",
		"matmul",
		"cosine",
		"distance",
	),
	"a?": vector,
	"b?": vector,
	"rows?": "number.integer >= 1",
	"inner?": "number.integer >= 1",
	"cols?": "number.integer >= 1",
	"device?": device,
});
const kernelSchema = type({
	"+": "reject",
	expression: "1 <= string <= 1024",
	a: vector,
	"b?": vector,
	"device?": device,
});

// A tool reference obtained without its wrapper (or in another tool's approval scope)
// must not authorize a prompt-gated operation. Bind only the final, post-hook arguments.
const bindings = new WeakMap<object, { name: string; args: unknown; expression: unknown }>();
function bindApprovalTargets(this: { name: string }, args: unknown): void {
	const scope = toolApprovalScopeToken();
	if (scope) bindings.set(scope, { name: this.name, args, expression: isRecord(args) ? args.expression : undefined });
}

function requireAccess(tool: GpuTool | GpuKernelTool, session: ToolSession, args: unknown): void {
	const scope = toolApprovalScopeToken();
	const binding = scope && bindings.get(scope);
	if (scope) bindings.delete(scope);
	const { settings } = session;
	if (!cfgGpuEnabled.get(settings)) throw new ToolError("GPU compute is disabled (gpu.enabled).");
	if (tool.name === "gpu_kernel" && !cfgGpuProgrammable.get(settings)) {
		throw new ToolError("Custom GPU expressions are disabled (gpu.programmable).");
	}
	const { approvalMode, userPolicies } = resolveApprovalFromContext(session);
	const restrictions = approvalRestrictions(settings, session.cwd);
	const resolved = resolveApproval(tool, args, approvalMode, userPolicies, undefined, restrictions);
	if (resolved.policy === "deny") throw denyError(resolved, tool.name);
	if (
		resolved.policy === "prompt" &&
		(!binding ||
			binding.name !== tool.name ||
			binding.args !== args ||
			!isRecord(args) ||
			binding.expression !== args.expression)
	) {
		throw new ToolError(`${tool.name} requires interactive approval for this call.`);
	}
}

const PREVIEW_VALUES = 64;
async function compute(session: ToolSession, job: GpuJob, signal?: AbortSignal): Promise<AgentToolResult> {
	const { device, values } = await gpuClient.compute(job, signal);
	throwIfAborted(signal);
	// The worker guarantees finite f32 values. Join directly rather than boxing a million numbers.
	const json = () => `{"device":${JSON.stringify(device)},"values":[${values.join(",")}]}`;
	if (values.length <= PREVIEW_VALUES) return toolResult().text(json()).done();

	const name = job.op === "kernel" ? "gpu_kernel" : "gpu";
	const artifact = await (session.allocateOutputArtifact?.(name) ??
		session.getArtifactManager?.()?.allocatePath(name));
	throwIfAborted(signal);
	if (!artifact?.id || !artifact.path) throw new ToolError("Large GPU results require session artifact storage.");
	await writeArtifact(artifact.path, json());
	throwIfAborted(signal);
	// Only a complete result has `values`. No details: the eval bridge returns the JSON text directly.
	const preview = Array.from(values.subarray(0, PREVIEW_VALUES));
	return toolResult()
		.text(JSON.stringify({ device, count: values.length, preview, artifact: `artifact://${artifact.id}` }))
		.done();
}

export class GpuTool implements AgentTool<typeof gpuSchema> {
	readonly name = "gpu";
	readonly label = "GPU Compute";
	readonly loadMode = "discoverable";
	readonly summary = "Compute vector, matrix, reduction and similarity operations on GPU or CPU";
	readonly description = gpuDescription.trim();
	readonly parameters = gpuSchema;
	readonly strict = true;
	readonly approval = "read" as const;
	readonly bindApprovalTargets = bindApprovalTargets;

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: typeof gpuSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		requireAccess(this, this.session, params);
		if (!gpuSchema.allows(params)) throw new ToolError("Invalid GPU operation, numeric arrays or dimensions.");
		const { op, a, b, rows, inner, cols, device } = params;
		if (op === "status" || op === "warm") {
			if (a || b || rows || inner || cols || device) throw new ToolError(`${op} accepts only op.`);
			const status = op === "warm" ? await gpuClient.warm() : gpuClient.status();
			throwIfAborted(signal);
			return toolResult().text(JSON.stringify(status)).done();
		}
		if (!a) throw new ToolError(`${op} requires a.`);
		return compute(
			this.session,
			{ op, a: new Float32Array(a), b: b && new Float32Array(b), rows, inner, cols, device },
			signal,
		);
	}
}

export class GpuKernelTool implements AgentTool<typeof kernelSchema> {
	readonly name = "gpu_kernel";
	readonly label = "GPU Expression";
	readonly loadMode = "discoverable";
	readonly summary = "Evaluate a custom elementwise numeric expression on GPU or CPU";
	readonly description = kernelDescription.trim();
	readonly parameters = kernelSchema;
	readonly strict = true;
	readonly approval = (): ToolApprovalDecision => {
		if (!cfgGpuRequireApproval.get(this.session.settings)) return "exec";
		return {
			tier: "exec",
			policy: "prompt",
			override: true,
			reason: "Run a custom numeric expression on the GPU or CPU for this call only.",
		};
	};
	readonly formatApprovalDetails = (args: unknown): string[] => {
		if (!isRecord(args)) return [];
		return formatApprovalArguments({
			expression: args.expression,
			device: args.device ?? "auto",
			count: Array.isArray(args.a) ? args.a.length : 0,
		});
	};
	readonly bindApprovalTargets = bindApprovalTargets;

	constructor(private readonly session: ToolSession) {}

	static createIf(session: ToolSession): GpuKernelTool | null {
		if (!cfgGpuEnabled.get(session.settings) || !cfgGpuProgrammable.get(session.settings)) return null;
		return new GpuKernelTool(session);
	}

	async execute(_id: string, params: typeof kernelSchema.infer, signal?: AbortSignal): Promise<AgentToolResult> {
		throwIfAborted(signal);
		requireAccess(this, this.session, params);
		if (!kernelSchema.allows(params)) throw new ToolError("Invalid GPU expression or numeric arrays.");
		const { expression, a, b, device } = params;
		return compute(
			this.session,
			{ op: "kernel", expression, a: new Float32Array(a), b: b && new Float32Array(b), device },
			signal,
		);
	}
}
