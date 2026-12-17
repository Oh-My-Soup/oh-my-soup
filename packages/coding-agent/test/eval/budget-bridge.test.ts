import { expect, it } from "bun:test";
import { assertEvalSpawnBudget, runEvalBudget } from "../../src/eval/budget-bridge";
import type { GoalModeState } from "../../src/goals/state";
import type { UsageStatistics } from "../../src/session/session-entries";
import type { ToolSession } from "../../src/tools";

type TurnBudget = { total: number | null; spent: number; hard: boolean };

interface BudgetParts {
	turn?: TurnBudget;
	goal?: { tokenBudget?: number; tokensUsed: number };
	usage?: number;
}

function makeSession(parts: BudgetParts): ToolSession {
	const goal = parts.goal && { enabled: true, mode: "active", goal: { id: "g1", status: "active", ...parts.goal } };
	return {
		getTurnBudget: parts.turn && (() => parts.turn),
		getGoalModeState: goal && (() => goal as GoalModeState),
		getUsageStatistics: parts.usage === undefined ? undefined : () => ({ output: parts.usage }) as UsageStatistics,
	} as unknown as ToolSession;
}

function spawnGate(parts: BudgetParts): string | undefined {
	try {
		assertEvalSpawnBudget(makeSession(parts));
		return undefined;
	} catch (error) {
		return (error as Error).message;
	}
}

it.each([
	[
		"a turn directive and a Goal Mode budget",
		{ turn: { total: 200_000, spent: 5_000, hard: true }, goal: { tokenBudget: 100_000, tokensUsed: 4_200 } },
	],
	["a Goal Mode budget alone", { goal: { tokenBudget: 100_000, tokensUsed: 4_200 } }],
	["usage statistics alone", { usage: 777 }],
	["an empty session", {}],
] as const)("runEvalBudget: refuses to report the token budget with %s", async (_label, parts) => {
	await expect(runEvalBudget({}, { session: makeSession(parts) })).rejects.toThrow(
		"Inspecting the remaining token budget is disabled.",
	);
});

it.each([
	[
		"a spent hard turn directive wins over an unspent Goal Mode budget",
		{ turn: { total: 5_000, spent: 5_000, hard: true }, goal: { tokenBudget: 100_000, tokensUsed: 4_200 } },
		"agent() blocked: turn token budget exhausted. Raise or drop the +Nk! ceiling to continue.",
	],
	[
		"an unspent hard turn directive wins over a spent Goal Mode budget",
		{ turn: { total: 200_000, spent: 5_000, hard: true }, goal: { tokenBudget: 4_000, tokensUsed: 4_200 } },
		undefined,
	],
	["a spent advisory turn budget does not block", { turn: { total: 1_000, spent: 50_000, hard: false } }, undefined],
	[
		"a ceiling-less turn directive falls through to a spent Goal Mode budget",
		{ turn: { total: null, spent: 7_777, hard: false }, goal: { tokenBudget: 4_000, tokensUsed: 4_200 } },
		"agent() blocked: Goal Mode token budget exhausted. Raise or clear the goal budget to continue.",
	],
	["a budgetless goal has no ceiling", { goal: { tokensUsed: 1_234 } }, undefined],
	["usage statistics impose no ceiling", { usage: 777 }, undefined],
	["an empty session has no ceiling", {}, undefined],
] as const)("assertEvalSpawnBudget: %s", (_label, parts, expected) => {
	expect(spawnGate(parts)).toBe(expected);
});
