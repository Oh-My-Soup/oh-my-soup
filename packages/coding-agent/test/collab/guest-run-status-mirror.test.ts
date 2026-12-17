/**
 * Contract: a collab guest drives its run status, OSC 9;4 progress and working
 * rows from the host's mirrored run, compaction and retry state, and settles
 * them when it leaves. A scripted host socket drives a real CollabGuestLink
 * through a real EventController.
 */
import { afterEach, beforeEach, describe, expect, it, spyOn, vi } from "bun:test";
import * as fsp from "node:fs/promises";
import type { CollabFrame } from "@oh-my-soup/pi-coding-agent/collab/protocol";
import { resetSettingsForTest, Settings, settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { MappedExtensionEvent } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/lifecycle-mirror";
import { EventController } from "@oh-my-soup/pi-coding-agent/modes/controllers/event-controller";
import { AgentRegistry } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import type { AgentSessionEvent } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { cfgTerminalShowProgress } from "@oh-my-soup/pi-coding-agent/modes/settings";
import { EventBus } from "@oh-my-soup/pi-coding-agent/utils/event-bus";
import * as runStatus from "@oh-my-soup/pi-coding-agent/utils/run-status";
import { createInteractiveModeContext } from "../helpers/interactive-mode-context";
import { assistantMessage, runDeferred, type ScriptedRoom, scriptedRoom } from "../helpers/tcodingagen21";
import { installInMemoryRelay, uninstallInMemoryRelay } from "./helpers/in-memory-relay";

const runner = { hasHandlers: () => true, emit: async (_event: MappedExtensionEvent): Promise<unknown> => undefined };

beforeEach(() => {
	AgentRegistry.resetGlobalForTests();
	installInMemoryRelay();
	spyOn(Bun, "write").mockResolvedValue(0);
	spyOn(fsp, "rename").mockResolvedValue(undefined);
});

afterEach(async () => {
	vi.useRealTimers();
	await runDeferred();
	vi.restoreAllMocks();
	uninstallInMemoryRelay();
	AgentRegistry.resetGlobalForTests();
	resetSettingsForTest();
});

function openRoom(opts: { isStreaming?: boolean; eventController?: EventController } = {}): Promise<ScriptedRoom> {
	return scriptedRoom({
		ctx: {
			session: { extensionRunner: runner },
			eventBus: new EventBus(),
			...(opts.eventController && { eventController: opts.eventController }),
		},
		welcome: opts.isStreaming ? { state: { ...welcomeState, isStreaming: true } } : undefined,
	});
}

const welcomeState = {
	isStreaming: false,
	queuedMessageCount: 0,
	sessionName: "host session",
	cwd: "/tmp",
	participants: [{ name: "Host", role: "host" as const }],
};

function sendEvents(room: ScriptedRoom, ...events: object[]): void {
	for (const event of events) room.send({ t: "event", event } as CollabFrame);
}

const agentEnd = { type: "agent_end", messages: [], isTerminal: true };
/** A trailing dispatch settles only after every event queued ahead of it. */
const drained = (controller: EventController) =>
	controller.dispatchSessionEvent({ type: "turn_start" } as AgentSessionEvent);

describe("collab guest run status mirror", () => {
	it("publishes the host's run as the guest's run status and OSC 9;4 progress", async () => {
		resetSettingsForTest();
		await Settings.init({ inMemory: true });
		cfgTerminalShowProgress.set(settings, true);
		const report = spyOn(runStatus, "setRunStatus").mockImplementation(() => {});
		const setProgress = vi.fn((_busy: boolean) => {});
		const controller = new EventController(createInteractiveModeContext({ setTerminalProgress: setProgress }));
		const room = await openRoom({ eventController: controller });
		sendEvents(room, { type: "agent_start" });
		await room.barrier();
		await drained(controller);
		expect(report).toHaveBeenLastCalledWith({ state: "working" });

		sendEvents(room, { ...agentEnd, messages: [assistantMessage("result")] });
		await room.barrier();
		await drained(controller);
		expect(report).toHaveBeenLastCalledWith({ state: "done" });
		expect(setProgress.mock.calls.map(([busy]) => busy)).toEqual([true, false]);
	});

	it("drops the host's run from the run status and progress when the guest leaves mid-run", async () => {
		resetSettingsForTest();
		await Settings.init({ inMemory: true });
		cfgTerminalShowProgress.set(settings, true);
		const report = spyOn(runStatus, "setRunStatus").mockImplementation(() => {});
		const setProgress = vi.fn((_busy: boolean) => {});
		const controller = new EventController(createInteractiveModeContext({ setTerminalProgress: setProgress }));
		const room = await openRoom({ eventController: controller });
		sendEvents(room, { type: "agent_start" });
		await room.barrier();
		await drained(controller);
		expect(report).toHaveBeenLastCalledWith({ state: "working" });

		await room.guest.leave("mid-run");
		await drained(controller);
		expect(report).toHaveBeenLastCalledWith({ state: "idle" });
		expect(setProgress.mock.calls.map(([busy]) => busy)).toEqual([true, false]);
	});
});

describe("collab guest compaction and leave reconciliation", () => {
	const compactionStart = {
		type: "auto_compaction_start",
		reason: "threshold",
		action: "context-full",
	} as AgentSessionEvent;

	async function realControllerRoom() {
		resetSettingsForTest();
		await Settings.init({ inMemory: true });
		cfgTerminalShowProgress.set(settings, true);
		const setProgress = vi.fn((_busy: boolean) => {});
		const ctx = createInteractiveModeContext({
			setTerminalProgress: setProgress,
		});
		const controller = new EventController(ctx);
		const clearWorking = vi.fn(() => true);
		const room = await scriptedRoom({
			ctx: {
				session: { extensionRunner: runner },
				eventBus: new EventBus(),
				eventController: controller,
				clearWorking,
			},
		});
		return { ctx, controller, setProgress, clearWorking, room };
	}

	it("keeps terminal progress active across an idle state frame with isCompacting: true, then clears on isCompacting: false", async () => {
		const { controller, setProgress, room } = await realControllerRoom();

		sendEvents(room, compactionStart);
		await room.barrier();
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(true);

		room.send({ t: "state", state: { ...welcomeState, isStreaming: false, isCompacting: true } } as CollabFrame);
		await room.barrier();
		await drained(controller);
		expect(setProgress).not.toHaveBeenLastCalledWith(false);

		room.send({ t: "state", state: { ...welcomeState, isStreaming: false, isCompacting: false } } as CollabFrame);
		await room.barrier();
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(false);
	});

	it("leaves active compaction progress and working row intact when an older host omits compaction flags", async () => {
		const { controller, setProgress, clearWorking, room } = await realControllerRoom();
		clearWorking.mockClear();

		sendEvents(room, compactionStart);
		await room.barrier();
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(true);

		room.send({ t: "state", state: { ...welcomeState, isStreaming: false } } as CollabFrame);
		await room.barrier();
		await drained(controller);
		expect(setProgress).not.toHaveBeenLastCalledWith(false);
		expect(clearWorking).toHaveBeenCalledWith("turn");
		expect(clearWorking).not.toHaveBeenCalledWith("compaction");
	});

	it("clears stale compaction progress on an idle welcome from an older host that omits compaction flags", async () => {
		const { controller, setProgress, room } = await realControllerRoom();

		sendEvents(room, compactionStart);
		await room.barrier();
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(true);

		room.sendWelcome();
		await room.barrier();
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(false);
	});

	it("resets terminal progress and run status to idle when leaving a room during idle compaction", async () => {
		const report = spyOn(runStatus, "setRunStatus").mockImplementation(() => {});
		const { controller, setProgress, room } = await realControllerRoom();

		sendEvents(room, compactionStart);
		await room.barrier();
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(true);

		await room.guest.leave("done");
		await drained(controller);
		expect(setProgress).toHaveBeenLastCalledWith(false);
		expect(report).toHaveBeenLastCalledWith({ state: "idle" });
	});

	it("resets run status to idle when leaving a room after a settled done turn", async () => {
		const report = spyOn(runStatus, "setRunStatus").mockImplementation(() => {});
		const { controller, room } = await realControllerRoom();

		sendEvents(room, { type: "agent_start" }, { type: "agent_end", messages: [assistantMessage("all good")] });
		await room.barrier();
		await drained(controller);
		expect(report).toHaveBeenLastCalledWith({ state: "done" });

		await room.guest.leave("done");
		await drained(controller);
		expect(report).toHaveBeenLastCalledWith({ state: "idle" });
	});
});
