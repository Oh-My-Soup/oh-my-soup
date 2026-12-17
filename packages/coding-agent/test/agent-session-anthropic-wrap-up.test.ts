import { afterEach, expect, it } from "bun:test";
import { createMockModel } from "@oh-my-soup/pi-ai/providers/mock";
import { anthropicSlowModeLanes } from "@oh-my-soup/pi-coding-agent/session/anthropic-slow-mode";
import { stubTool, useSessionHarness } from "./helpers/agent-session-9";

const LANE = "cred:wrap-up-session-test";
const h = useSessionHarness();
afterEach(() => anthropicSlowModeLanes.lane(LANE).reset());

/** Two tool turns then a stop, on a Claude account already running on the wrap-up allowance; returns each turn's wrap-up hint count. */
async function run(slowMode: "off" | "auto") {
	const step = { type: "toolCall" as const, name: "step", arguments: {} };
	const mock = createMockModel({
		provider: "anthropic",
		id: "claude-test",
		responses: [
			{ content: [{ ...step, id: "tc-1" }] },
			{ content: [{ ...step, id: "tc-2" }] },
			{ content: ["Done."] },
		],
	});
	const hints: number[] = [];
	const tool = stubTool("step");
	const { session } = h.create({
		model: mock,
		tools: [tool],
		toolRegistry: new Map([[tool.name, tool]]),
		streamFn: (model, context, options) => {
			hints.push(JSON.stringify(context.messages).split("wrap-up allowance").length - 1);
			return mock.stream(model, context, options);
		},
		settings: { "compaction.enabled": false, "todo.enabled": false, "providers.anthropic.slowMode": slowMode },
	});
	const nowSec = Math.floor(Date.now() / 1000);
	anthropicSlowModeLanes.hooks({}).observe(
		{
			graceUtilization: { fiveHour: 0.3, sevenDay: 0 },
			fiveHourResetAtSec: nowSec + 3_600,
			weeklyResetAtSec: nowSec + 400_000,
			unifiedLimitClaim: false,
			overageInUse: false,
		},
		LANE,
	);
	session.noteAnthropicSlowModeLane(LANE);
	await session.prompt("go");
	await session.waitForIdle();
	return { session, hints };
}

it("tracks wrap-up allowance state for the status line without steering usage warnings into model context", async () => {
	const { session, hints } = await run("off");
	expect(hints).toEqual([0, 0, 0]);
	expect(session.getUsageLimitState()).toEqual({
		stage: "wrap_up",
		resetsAtSec: expect.any(Number),
		extraUsage: false,
	});
});

it("keeps working without the hint when /slow on lets low priority pick up", async () => {
	expect((await run("auto")).hints).toEqual([0, 0, 0]);
});
