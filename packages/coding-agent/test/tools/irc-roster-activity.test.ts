import { afterEach, beforeEach, describe, expect, it, mock, spyOn } from "bun:test";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { IrcBus, IrcWaitCycleError } from "@oh-my-soup/pi-coding-agent/irc/bus";
import { AgentLifecycleManager } from "@oh-my-soup/pi-coding-agent/registry/agent-lifecycle";
import { AgentRegistry, type AgentRegistryApi } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { WaitTool } from "@oh-my-soup/pi-coding-agent/tools/wait";

let registry: AgentRegistryApi;
const register = (id: string, status?: "running" | "idle") =>
	registry.register({ id, displayName: "task", kind: "sub", session: null, status });

beforeEach(() => {
	AgentRegistry.resetGlobalForTests();
	AgentLifecycleManager.resetGlobalForTests();
	IrcBus.resetGlobalForTests();
	registry = AgentRegistry.global();
});
afterEach(() => {
	IrcBus.resetGlobalForTests();
	AgentRegistry.resetGlobalForTests();
	mock.restore();
});

it("refreshes lastActivity on every heartbeat, including repeated identical gists", () => {
	const now = spyOn(Date, "now").mockReturnValue(1_000);
	register("Worker", "running");
	for (const at of [60_000, 90_000]) {
		now.mockReturnValue(at);
		registry.setActivity("Worker", "running bash");
		expect(registry.get("Worker")?.lastActivity).toBe(at);
	}
});

it("clears activity when a peer leaves running and ignores heartbeats while not running", () => {
	register("Done", "running");
	registry.setActivity("Done", "running bash");
	expect(registry.get("Done")?.activity).toBe("running bash");
	registry.setStatus("Done", "idle");
	expect(registry.get("Done")?.activity).toBeUndefined();
	registry.setActivity("Done", "running bash");
	expect(registry.get("Done")?.activity).toBeUndefined();
});

it("ignores heartbeats it cannot attribute: an unknown id or a previous run whose id was reused", () => {
	const before = registry.list().length;
	registry.setActivity("Ghost", "noop");
	expect(registry.get("Ghost")).toBeUndefined();
	expect(registry.list().length).toBe(before);
	const old = register("Reused");
	const current = register("Reused");
	registry.setActivity("Reused", "compiling", current);
	registry.setActivity("Reused", "reading", old);
	expect(registry.get("Reused")?.activity).toBe("compiling");
});

it("normalizes a multi-line activity gist to one bounded line", () => {
	register("Noisy", "running");
	registry.setActivity("Noisy", "editing\n- fake roster line\twith tabs");
	expect(registry.get("Noisy")?.activity).toBe("editing - fake roster line with tabs");
});

describe("wait agent activity", () => {
	const SELF_ID = "Main";

	it("reports current activity without adding an empty activity clause", async () => {
		registry.register({ id: SELF_ID, displayName: "main", kind: "main", session: null, status: "running" });
		registry.register({
			id: "AuthScout",
			displayName: "Auth-flow security reviewer",
			kind: "sub",
			parentId: SELF_ID,
			session: { isStreaming: true } as never,
			status: "running",
		});
		registry.register({
			id: "Quiet",
			displayName: "task",
			kind: "sub",
			parentId: SELF_ID,
			session: { isStreaming: true } as never,
			status: "running",
		});
		registry.setActivity("AuthScout", "auditing the token refresh path");

		const result = await new WaitTool({
			cwd: process.cwd(),
			settings: Settings.isolated(),
			agentRegistry: registry,
			asyncJobManager: undefined,
			getAgentId: () => SELF_ID,
		} as unknown as ToolSession).execute("call", {});
		const text = result.content[0]?.type === "text" ? result.content[0].text : "";
		const activeLine = text.split("\n").find(line => line.includes("AuthScout"));
		const quietLine = text.split("\n").find(line => line.includes("Quiet"));

		expect(activeLine).toContain("auditing the token refresh path");
		expect(activeLine).not.toContain("undefined");
		expect(quietLine).toBeDefined();
		expect(quietLine).not.toContain("— ,");
		expect(quietLine).not.toContain("undefined");
		expect(result.details?.agents?.map(agent => agent.id)).toEqual(["AuthScout", "Quiet"]);
	});

	it("detects circular waits when worker wake sources are asynchronous", async () => {
		const bus = new IrcBus(registry);
		const controller = new AbortController();
		const first = bus
			.wait("First", { directOnly: true }, 0, controller.signal, {
				wakeSources: { registry, read: async () => ({ agents: ["Second"], independent: false }) },
			})
			.catch((error: unknown) => error);
		const second = bus
			.wait("Second", { directOnly: true, repliesFrom: ["First"] }, 0, controller.signal, {
				wakeSources: { registry, read: async () => ({ agents: ["First"], independent: false }) },
			})
			.catch((error: unknown) => error);
		try {
			expect(await Promise.race([first, second])).toBeInstanceOf(IrcWaitCycleError);
		} finally {
			controller.abort();
			await Promise.allSettled([first, second]);
		}
	});
});
