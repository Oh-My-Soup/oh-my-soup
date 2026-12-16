import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { digestOutput } from "@oh-my-soup/pi-natives";
import type { OutputMeta } from "@oh-my-soup/pi-tui/tools/output-meta";
import { isRecord } from "@oh-my-soup/pi-utils";
import digestDescription from "../../prompts/tools/digest.md" with { type: "text" };
import type { ToolSession } from "..";
import { renderError, throwIfAborted, ToolError } from "../tool-errors";
import { toolResult } from "../tool-result";
import { digestArtifactPattern, readDigestArtifact } from "./digest-artifacts";

const artifact = type("string").matching(digestArtifactPattern);
const digestSchema = type({
	"+": "reject",
	source: artifact.describe("Current session artifact, e.g. artifact://7"),
	"mode?": type.enumerated("auto", "errors", "patterns", "delta", "stats", "expand"),
	"budget?": type("64 <= number.integer <= 16000").describe("Maximum output tokens (default 1200)"),
	"compare?": artifact.describe("Baseline artifact; implies delta"),
	"group?": type("1 <= number.integer <= 4294967295").describe("expand: group number from this source"),
	"offset?": type("0 <= number.integer <= 4294967295").describe("expand: occurrences to skip (default 0)"),
});

type DigestParams = typeof digestSchema.infer;
type DigestDetails = DigestParams & { groups: number; omitted: number; meta?: OutputMeta };

export class DigestTool implements AgentTool<typeof digestSchema, DigestDetails> {
	readonly name = "digest";
	readonly label = "Digest";
	readonly loadMode = "discoverable";
	readonly approval = "read" as const;
	readonly summary = "Group saved output, compare runs and expand raw occurrences without rerunning commands";
	readonly description = digestDescription.trim();
	readonly parameters = digestSchema;
	readonly strict = true;
	readonly approvalCacheTargets = (args: unknown): string[] => {
		if (!isRecord(args)) return [];
		return [args.source, args.compare].filter(
			(value): value is string => typeof value === "string" && digestArtifactPattern.test(value),
		);
	};

	constructor(private readonly session: ToolSession) {}

	async execute(_id: string, params: DigestParams, signal?: AbortSignal): Promise<AgentToolResult<DigestDetails>> {
		throwIfAborted(signal);
		const { source, compare, budget = 1200, group, offset } = params;
		let mode = params.mode ?? "auto";
		if (compare !== undefined && mode === "auto") mode = "delta";
		if ((mode === "delta") !== (compare !== undefined)) {
			throw new ToolError("Delta requires compare: the baseline artifact. Omit compare for other modes.");
		}
		if (mode === "expand" ? group === undefined : group !== undefined || offset !== undefined) {
			throw new ToolError("Use mode:'expand' with a group number and optional offset; omit both for other modes.");
		}
		const current = readDigestArtifact(this.session, source, signal);
		const [text, baseline] = await Promise.all([
			current,
			compare === undefined
				? undefined
				: compare === source
					? current
					: readDigestArtifact(this.session, compare, signal),
		]);
		throwIfAborted(signal);
		try {
			const report = await digestOutput({ text, mode, budget, compare: baseline, group, offset, signal });
			throwIfAborted(signal);
			return toolResult<DigestDetails>({ ...params, mode, budget, groups: report.groups, omitted: report.omitted })
				.text(report.text)
				.sourceInternal(source)
				.pagedSource()
				.done();
		} catch (error) {
			throwIfAborted(signal);
			throw new ToolError(renderError(error));
		}
	}
}
