import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import type { BeliefClaim } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { formatCount, isRecord, prompt } from "@oh-my-soup/pi-utils";
import { isGlobalMemoryScopeAvailable } from "../memory-backend/global-scope";
import { cfgMemoryBackend } from "../memory-backend/settings";
import { evidenceDigest } from "../mnemopi/evidence";
import { cfgMnemopiContradictionMode } from "../mnemopi/settings";
import retainDescription from "../prompts/tools/retain.md" with { type: "text" };
import type { ToolSession } from ".";
import type { MemoryRetainDetails } from "./details/memory";
import { hasRecallBackend, requireHindsight, requireMnemopi } from "./memory-tool-support";

const retainItem = {
	content: type("string").describe("information to remember"),
	"context?": type("string").describe("source context"),
};
/** Offered only where every project recalls a global item; see {@link isGlobalMemoryScopeAvailable}. */
const scopeFields = {
	"scope?": type("'project' | 'global'").describe(
		"storage scope; defaults to project, global is for durable cross-project knowledge",
	),
};
const claimText = (max: number) => type("string").atMostLength(max).matching(/\S/);
const beliefSchema = type({
	"+": "reject",
	subject: claimText(256),
	predicate: claimText(128).describe("property of the subject, e.g. test command"),
	value: claimText(1024),
	"cardinality?": type("'state' | 'single' | 'many'").describe("how values relate under the same condition"),
	"condition?": claimText(512).describe("circumstances where this value applies"),
	"correction?": type("boolean").describe("explicit correction of a previous value"),
	"sessionOnly?": type("boolean").describe("limit this claim to the current session"),
	"evidencePath?": claimText(1024).describe("project-relative text file supporting the claim"),
});
const beliefFields = { "belief?": beliefSchema, "+": "reject" } as const;
const memoryRetainSchemaBase = type({
	items: type(retainItem).array().atLeastLength(1).describe("memories to retain"),
});
const memoryRetainSchemaWithScope = type({
	items: type({ ...retainItem, ...scopeFields })
		.array()
		.atLeastLength(1)
		.describe("memories to retain"),
});
const projectBeliefSchema = type({
	items: type({ ...retainItem, ...beliefFields })
		.array()
		.atLeastLength(1)
		.describe("memories to retain"),
});
const scopedBeliefSchema = type({
	items: type({ ...retainItem, ...scopeFields, ...beliefFields })
		.array()
		.atLeastLength(1)
		.describe("memories to retain"),
});

type MemoryRetainSchema =
	| typeof memoryRetainSchemaBase
	| typeof memoryRetainSchemaWithScope
	| typeof projectBeliefSchema
	| typeof scopedBeliefSchema;

export type MemoryRetainParams = typeof scopedBeliefSchema.infer;

async function prepareBelief(session: ToolSession, cwd: string, input: typeof beliefSchema.infer) {
	const claim = {
		subject: input.subject.trim(),
		predicate: input.predicate.trim(),
		value: input.value.trim(),
		...(input.cardinality !== undefined && { cardinality: input.cardinality }),
		...(input.condition !== undefined && { condition: input.condition.trim() }),
		...(input.correction !== undefined && { correction: input.correction }),
		...(input.sessionOnly !== undefined && { sessionOnly: input.sessionOnly }),
	};
	if (input.evidencePath === undefined) return claim;
	const file = input.evidencePath.replaceAll("\\", "/");
	const digest = path.relative(session.cwd, cwd) === "" ? await evidenceDigest(cwd, file, session) : undefined;
	if (!digest) {
		throw new Error(
			"evidencePath must name a permitted, non-sensitive workspace text file up to 1 MiB without links",
		);
	}
	return { ...claim, evidence: { path: file, digest } } satisfies BeliefClaim;
}

export class MemoryRetainTool implements AgentTool<MemoryRetainSchema, MemoryRetainDetails> {
	readonly name = "retain";
	/** A global item reaches every project's recall, so it needs the same approval as a file write. */
	readonly approval = (args: unknown) =>
		isRecord(args) && Array.isArray(args.items) && args.items.some(item => isRecord(item) && item.scope === "global")
			? "write"
			: "read";
	readonly label = "Retain";

	get #beliefsEnabled(): boolean {
		if (cfgMemoryBackend.get(this.session.settings) !== "mnemopi") return false;
		// Discovery can precede session initialization. A running session owns its config snapshot.
		const state = this.session.getMnemopiSessionState?.();
		const mode = state?.config?.contradictionMode ?? cfgMnemopiContradictionMode.get(this.session.settings);
		return mode !== "off";
	}

	get description(): string {
		return prompt.render(retainDescription, {
			globalScope: isGlobalMemoryScopeAvailable(this.session),
			beliefs: this.#beliefsEnabled,
		});
	}
	get parameters(): MemoryRetainSchema {
		const scoped = isGlobalMemoryScopeAvailable(this.session);
		if (this.#beliefsEnabled) return scoped ? scopedBeliefSchema : projectBeliefSchema;
		return scoped ? memoryRetainSchemaWithScope : memoryRetainSchemaBase;
	}
	readonly strict = true;
	readonly loadMode = "discoverable";
	readonly summary = "Store important facts in long-term memory";

	constructor(private readonly session: ToolSession) {}

	static createIf(session: ToolSession): MemoryRetainTool | null {
		return hasRecallBackend(session) ? new MemoryRetainTool(session) : null;
	}

	async execute(toolCallId: string, params: MemoryRetainParams): Promise<AgentToolResult<MemoryRetainDetails>> {
		const { items } = params;
		const count = items.length;
		const anyGlobal = items.some(item => item.scope === "global");
		if (items.some(item => item.belief !== undefined)) {
			if (!this.#beliefsEnabled) {
				throw new Error("Structured beliefs require Mnemopi contradiction mode shadow or active.");
			}
			if (!this.parameters.allows(params)) throw new Error("Invalid retain item or belief fields.");
			if (items.some(item => item.scope === "global" && item.belief?.evidencePath !== undefined)) {
				throw new Error("A global belief cannot depend on a project evidencePath.");
			}
		}
		if (cfgMemoryBackend.get(this.session.settings) === "mnemopi") {
			const state = requireMnemopi(this.session);
			// Resolve the global bank first, so an unsupported scoping mode rejects the batch before any item is stored.
			const globalTarget = anyGlobal ? state.getGlobalRetainTarget() : undefined;
			// A failed write stored nothing. Stop there and say why, and what the batch kept, so the caller retries
			// only what failed instead of trusting a success count.
			const storedIds: string[] = [];
			for (const [index, item] of items.entries()) {
				try {
					const cwd = state.session.sessionManager.getCwd();
					const belief = item.belief ? await prepareBelief(this.session, cwd, item.belief) : undefined;
					const id = await state.rememberScoped(
						item.content,
						{
							source: "coding-agent-retain",
							importance: 0.75,
							metadata: {
								session_id: state.sessionId,
								cwd,
								context: item.context ?? null,
								tool: "retain",
								...(belief && { belief }),
								...(item.scope === "global" ? { beliefGlobal: true } : { rewardProject: true }),
							},
							scope: "bank",
							extract: true,
							extractEntities: true,
							veracity: "tool",
							memoryType: "fact",
						},
						item.scope === "global" ? globalTarget : undefined,
					);
					storedIds.push(id);
				} catch (error) {
					const reason = error instanceof Error ? error.message : String(error);
					const kept =
						storedIds.length === 0
							? "Nothing was stored."
							: `Stored before the failure and kept: ${storedIds.map((id, i) => `item ${i + 1} (id ${id})`).join(", ")}.`;
					const untried = index + 1 < count ? " Later items were not attempted." : "";
					throw new Error(`Mnemopi did not store item ${index + 1} of ${count}: ${reason}. ${kept}${untried}`, {
						cause: error,
					});
				}
			}
			return { content: [{ type: "text", text: `${formatCount("memory", count)} stored.` }], details: { count } };
		}

		const state = requireHindsight(this.session);
		// Check before queueing anything, so a disabled or unsupported global scope rejects the whole batch.
		if (anyGlobal) state.assertGlobalRetainAvailable();
		// Acknowledge only once the whole call is on disk; delivery happens on a later flush.
		await state.enqueueRetain(toolCallId, items);
		return { content: [{ type: "text", text: `${formatCount("memory", count)} queued.` }], details: { count } };
	}
}
