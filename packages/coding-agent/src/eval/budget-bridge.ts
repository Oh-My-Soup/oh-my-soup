/**
 * Host-side handler for the eval `budget` helper.
 *
 * Agents may not inspect the remaining token budget: the `budget` helper is
 * refused. The ceiling itself is still resolved here. Precedence: a
 * `+Nk`/`+Nk!` per-turn directive (the user's immediate intent) wins; otherwise
 * an active Goal Mode budget; otherwise no ceiling.
 * {@link assertEvalSpawnBudget} enforces the resolved ceiling for eval `agent()`.
 */
import type { ToolSession } from "../tools";
import { ToolError } from "../tools/tool-errors";
import type { JsStatusEvent } from "./js/shared/types";

/** Synthetic bridge name reserved for the `budget` helper across both runtimes. */
export const EVAL_BUDGET_BRIDGE_NAME = "__budget__";

export interface EvalBudgetBridgeOptions {
	session: ToolSession;
	signal?: AbortSignal;
	emitStatus?: (event: JsStatusEvent) => void;
}

export interface EvalBudgetResult {
	total: number | null;
	spent: number;
	/** Whether the ceiling is enforced (eval `agent()` throws past it) vs advisory. */
	hard: boolean;
}

/** Effective ceiling plus which setting imposed it (`null` when none applies). */
interface ResolvedEvalBudget extends EvalBudgetResult {
	source: "turn" | "goal" | null;
}

function resolveEvalBudget(session: ToolSession): ResolvedEvalBudget {
	const turn = session.getTurnBudget?.();
	if (turn && turn.total !== null) {
		return { total: turn.total, spent: turn.spent, hard: turn.hard, source: "turn" };
	}
	const goal = session.getGoalModeState?.();
	if (goal?.enabled && goal.goal) {
		const total = goal.goal.tokenBudget ?? null;
		return { total, spent: goal.goal.tokensUsed ?? 0, hard: total !== null, source: total === null ? null : "goal" };
	}
	const spent = turn?.spent ?? session.getUsageStatistics?.()?.output ?? 0;
	return { total: null, spent, hard: false, source: null };
}

/**
 * Handler for an eval cell's `budget` helper. Budget inspection is disabled, so
 * every call is refused; the bridge name stays reserved in both runtimes.
 */
export async function runEvalBudget(_args: unknown, _options: EvalBudgetBridgeOptions): Promise<EvalBudgetResult> {
	throw new ToolError("Inspecting the remaining token budget is disabled.");
}

/**
 * Gate eval `agent()` admission on the effective ceiling: `agent()` refuses once
 * a hard turn or Goal Mode budget is spent. The messages name the exhausted
 * budget without its counts, which agents may not inspect.
 */
export function assertEvalSpawnBudget(session: ToolSession): void {
	const { total, spent, hard, source } = resolveEvalBudget(session);
	if (!hard || total === null || spent < total) return;
	if (source === "goal") {
		throw new ToolError(
			"agent() blocked: Goal Mode token budget exhausted. Raise or clear the goal budget to continue.",
		);
	}
	throw new ToolError("agent() blocked: turn token budget exhausted. Raise or drop the +Nk! ceiling to continue.");
}
