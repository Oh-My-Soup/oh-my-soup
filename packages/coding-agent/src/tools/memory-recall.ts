import { type } from "@oh-my-soup/omstype";
import type { AgentTool, AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { pluralize, prompt, untilAborted, withLoopPhase } from "@oh-my-soup/pi-utils";
import { formatCurrentTime, formatMemories } from "../hindsight/content";
import recallDescription from "../prompts/tools/recall.md" with { type: "text" };
import { sessionMemoryToolRefs } from "../memory-backend/tool-names";
import { localRewards } from "../mnemopi/reward-owner";
import type { ToolSession } from ".";
import { cfgMemoryBackend } from "../memory-backend/settings";
import { hasRecallBackend, logFailure, requireHindsight, requireMnemopi } from "./memory-tool-support";

const memoryRecallSchema = type({
	query: type("string").describe("natural language search query"),
});

export type MemoryRecallParams = typeof memoryRecallSchema.infer;

interface RecallFound {
	count: number;
	formatted: string;
	/** Credits the delivered memories to the session's local rewards once the result reaches the model. */
	deliver?: () => void;
}

export class MemoryRecallTool implements AgentTool<typeof memoryRecallSchema> {
	readonly name = "recall";
	readonly approval = "read" as const;
	readonly label = "Recall";
	get description(): string {
		return prompt.render(recallDescription, {
			toolRefs: sessionMemoryToolRefs(this.session),
		});
	}
	readonly parameters = memoryRecallSchema;
	readonly strict = true;
	readonly loadMode = "discoverable";
	readonly summary = "Search memory for relevant prior context";

	constructor(private readonly session: ToolSession) {}

	static createIf(session: ToolSession): MemoryRecallTool | null {
		return hasRecallBackend(session) ? new MemoryRecallTool(session) : null;
	}

	async execute(_id: string, params: MemoryRecallParams, signal?: AbortSignal): Promise<AgentToolResult> {
		let deliver: (() => void) | undefined;
		const result = await untilAborted<AgentToolResult>(signal, async () => {
			const found = await this.#recall(params.query, signal);
			if (!found)
				return { content: [{ type: "text", text: "No relevant memories found." }], details: {}, useless: true };
			deliver = found.deliver;
			const text = `Found ${found.count} relevant ${pluralize("memory", found.count)} (as of ${formatCurrentTime()} UTC):\n\n${found.formatted}`;
			return { content: [{ type: "text", text }], details: {} };
		});
		// A cancelled lookup may still finish after untilAborted rejected.
		if (!signal?.aborted) deliver?.();
		return result;
	}

	/** The backend's matches, formatted; `undefined` when nothing matched. */
	#recall(query: string, signal: AbortSignal | undefined): Promise<RecallFound | undefined> {
		if (cfgMemoryBackend.get(this.session.settings) === "mnemopi") {
			const state = requireMnemopi(this.session);
			return logFailure("recall", { backend: "mnemopi", bank: state.config.bank }, async () => {
				const { cwd } = this.session;
				const { sessionId } = state;
				const rewards = localRewards(this.session, sessionId, cwd, state);
				const results = await state.recallResultsScoped(query);
				if (results.length === 0) return undefined;
				let deliver: (() => void) | undefined;
				if (rewards && !signal?.aborted && localRewards(this.session, sessionId, cwd, state) === rewards) {
					withLoopPhase("mnemopi.recall", () => rewards.rank(results));
					deliver = () => {
						if (localRewards(this.session, sessionId, cwd, state) === rewards) {
							withLoopPhase("mnemopi.recall", () => rewards.deliver(results));
						}
					};
				}
				return { count: results.length, formatted: state.formatScopedRecallWithIds(results), deliver };
			});
		}
		const state = requireHindsight(this.session);
		return logFailure("recall", { bankId: state.bankId }, async () => {
			const response = await state.client.recall(state.bankId, query, {
				budget: state.config.recallBudget,
				maxTokens: state.config.recallMaxTokens,
				types: state.config.recallTypes.length > 0 ? state.config.recallTypes : undefined,
				tags: state.recallTags,
				tagsMatch: state.recallTagsMatch,
			});
			const results = response.results ?? [];
			if (results.length === 0) return undefined;
			return { count: results.length, formatted: formatMemories(results) };
		});
	}
}
