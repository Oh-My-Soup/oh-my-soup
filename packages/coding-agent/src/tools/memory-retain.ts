import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import type { BeliefClaim } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import type { MemoryRetainDetails } from "@oh-my-soup/pi-tui/tools/memory";
import { isRecord, prompt, withLoopPhase } from "@oh-my-soup/pi-utils";
import { isHindsightConfigured, loadHindsightConfig } from "../hindsight/config";
import { isGlobalMemoryScopeAvailable } from "../memory-backend/global-scope";
import { cfgMemoryBackend } from "../memory-backend/settings";
import { evidenceDigest } from "../mnemopi/evidence";
import { cfgMnemopiContradictionMode } from "../mnemopi/settings";
import retainDescription from "../prompts/tools/retain.md" with { type: "text" };
import type { ToolSession } from ".";

const itemFields = {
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
	items: type(itemFields).array().atLeastLength(1).describe("memories to retain"),
});
const memoryRetainSchemaWithScope = type({
	items: type({ ...itemFields, ...scopeFields })
		.array()
		.atLeastLength(1)
		.describe("memories to retain"),
});
const projectBeliefSchema = type({
	items: type({ ...itemFields, ...beliefFields })
		.array()
		.atLeastLength(1)
		.describe("memories to retain"),
});
const scopedBeliefSchema = type({
	items: type({ ...itemFields, ...scopeFields, ...beliefFields })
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
		const backend = cfgMemoryBackend.get(session.settings);
		if (backend !== "hindsight" && backend !== "mnemopi") return null;
		if (backend === "hindsight" && !isHindsightConfigured(loadHindsightConfig(session.settings))) return null;
		return new MemoryRetainTool(session);
	}

	async execute(toolCallId: string, params: MemoryRetainParams): Promise<AgentToolResult<MemoryRetainDetails>> {
		const backend = cfgMemoryBackend.get(this.session.settings);
		const beliefs = this.#beliefsEnabled;
		if (params.items.some(item => item.belief !== undefined)) {
			if (!beliefs) throw new Error("Structured beliefs require Mnemopi contradiction mode shadow or active.");
			if (!this.parameters.allows(params)) throw new Error("Invalid retain item or belief fields.");
			if (params.items.some(item => item.scope === "global" && item.belief?.evidencePath !== undefined)) {
				throw new Error("A global belief cannot depend on a project evidencePath.");
			}
		}
		if (backend === "mnemopi") {
			const state = this.session.getMnemopiSessionState?.();
			if (!state) {
				throw new Error("Mnemopi backend is not initialised for this session.");
			}
			return withLoopPhase("mnemopi.retain", async () => {
				// Resolve the global bank first, so an unsupported scoping mode rejects the batch before any item is stored.
				const globalTarget = params.items.some(item => item.scope === "global")
					? state.getGlobalRetainTarget()
					: undefined;

				// A failed write stored nothing. Stop there and say why, and what the batch
				// kept, so the caller retries only what failed instead of trusting a
				// success count.
				const storedIds: string[] = [];
				for (const [index, item] of params.items.entries()) {
					let id: string;
					try {
						const cwd = state.session.sessionManager.getCwd();
						const belief = item.belief ? await prepareBelief(this.session, cwd, item.belief) : undefined;
						id = state.rememberScoped(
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
					} catch (error) {
						const reason = error instanceof Error ? error.message : String(error);
						const kept =
							storedIds.length === 0
								? "Nothing was stored."
								: `Stored before the failure and kept: ${storedIds.map((storedId, storedIndex) => `item ${storedIndex + 1} (id ${storedId})`).join(", ")}.`;
						const untried = index + 1 < params.items.length ? " Later items were not attempted." : "";
						throw new Error(
							`Mnemopi did not store item ${index + 1} of ${params.items.length}: ${reason}. ${kept}${untried}`,
							{ cause: error },
						);
					}
					storedIds.push(id);
				}

				const count = params.items.length;
				const noun = count === 1 ? "memory" : "memories";
				return {
					content: [{ type: "text", text: `${count} ${noun} stored.` }],
					details: { count },
				};
			});
		}

		const state = this.session.getHindsightSessionState?.();
		if (!state) {
			throw new Error("Hindsight backend is not initialised for this session.");
		}
		// Check before queueing anything, so a disabled or unsupported global scope rejects the whole batch.
		if (params.items.some(item => item.scope === "global")) {
			state.assertGlobalRetainAvailable();
		}

		// Acknowledge only once the whole call is on disk; delivery happens on a later flush.
		await state.enqueueRetain(toolCallId, params.items);

		const count = params.items.length;
		const noun = count === 1 ? "memory" : "memories";
		return {
			content: [{ type: "text", text: `${count} ${noun} queued.` }],
			details: { count },
		};
	}
}
