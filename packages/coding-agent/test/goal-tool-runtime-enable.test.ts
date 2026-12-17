import { expect, it } from "bun:test";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { cfgGoalEnabled } from "@oh-my-soup/pi-coding-agent/goals/settings";
import { LeanSessionKit } from "./helpers/sdk-lean-session";
import { beginSettingsTest, restoreSettingsTestState } from "./helpers/settings-test-state";

it.each([[true], [false]])("enables the goal tool at startup or after launch (#9444; startup: %s)", async atStartup => {
	const state = beginSettingsTest();
	try {
		await using kit = new LeanSessionKit("oms-goal-", { keys: ["anthropic"] });
		const settings = await Settings.init({ inMemory: true, cwd: kit.dir.path() });
		cfgGoalEnabled.set(settings, atStartup);
		const session = await kit.start({ settings, model: getBundledModel("anthropic", "claude-sonnet-4-5") });
		if (!atStartup) cfgGoalEnabled.set(settings, true);

		const tools = session.getEnabledToolNames().filter(name => name !== "goal");
		const goalState = await session.goalRuntime.createGoal({ objective: "test goal" });
		await session.setActiveToolsByName([...tools, "goal"]);
		session.setGoalModeState(goalState);

		expect(session.getEnabledToolNames()).toContain("goal");
		// The failing path in the report: `goal` is mounted as an xd:// device, so a real `xd://goal`
		// dispatch through the write transport must resolve the tool instead of failing with "No such tool".
		const write = session.agent.state.tools.find(tool => tool.name === "write");
		if (!write) throw new Error("Write transport missing with xd:// devices mounted");
		const result = await write.execute("goal-status", {
			path: "xd://goal",
			content: JSON.stringify({ op: "get" }),
		} as never);
		expect(result.isError ?? false).toBe(false);
		expect(result.content).toContainEqual({ type: "text", text: expect.stringContaining("test goal") });
	} finally {
		restoreSettingsTestState(state);
	}
});
