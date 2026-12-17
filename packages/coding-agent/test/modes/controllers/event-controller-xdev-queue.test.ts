/**
 * Exclusive `write xd://…` calls stay queued after `message_end` (which marks
 * every pending call args-complete) until that call's own `tool_execution_start`.
 */
import { afterEach, describe, expect, it } from "bun:test";
import type { AssistantMessage } from "@oh-my-soup/pi-ai";
import { settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { EventController } from "@oh-my-soup/pi-coding-agent/modes/controllers/event-controller";
import { cfgDisplaySmoothStreaming } from "@oh-my-soup/pi-coding-agent/modes/settings";
import type { InteractiveModeContext, PendingTool } from "@oh-my-soup/pi-coding-agent/modes/types";
import type { AgentSessionEvent } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { createInteractiveModeContext } from "../../helpers/interactive-mode-context";
import { blockText } from "../../helpers/transcript-text";
import { assistantMessage, messageUpdate, toolStart, useControllerEnv } from "../../helpers/ucodingagen14";

useControllerEnv();

// Contexts built by a test; their pending tool cards are sealed in afterEach.
const contexts: InteractiveModeContext[] = [];
afterEach(() => {
	for (const ctx of contexts.splice(0)) for (const tool of ctx.pendingTools.values()) tool.seal();
});

function deviceWrite(id: string, name: string, inner: Record<string, unknown>) {
	return {
		type: "toolCall" as const,
		id,
		name: "write",
		arguments: {
			path: `xd://${name}`,
			content: JSON.stringify(inner),
		},
	};
}

function createFixture(streamingMessage: AssistantMessage) {
	const pendingTools = new Map<string, PendingTool>();
	const ctx = createInteractiveModeContext({ streamingMessage, pendingTools });
	ctx.streaming = ctx.presentAssistant();
	contexts.push(ctx);
	const controller = new EventController(ctx);
	ctx.eventController = controller;
	return { controller, pendingTools };
}

function cardText(pendingTools: Map<string, PendingTool>, id: string): string {
	const card = pendingTools.get(id);
	if (!card) throw new Error(`expected pending tool ${id}`);
	return blockText(card.block, 120);
}

describe("EventController queues exclusive device writes until execution starts", () => {
	it("keeps the second exclusive xd:// write queued after message_end until its own start", async () => {
		cfgDisplaySmoothStreaming.set(settings, false);

		const searchArgs = { action: "grep_all", pattern: "Broken", scope: "game.StarterPlayer" };
		const scriptsArgs = { action: "get_source", instancePath: "game.Workspace.Thumper" };
		const search = deviceWrite("write-1", "mcp__ecoport_search", searchArgs);
		const scripts = deviceWrite("write-2", "mcp__ecoport_scripts", scriptsArgs);
		const streaming = assistantMessage([search, scripts], { stopReason: "toolUse" });
		const { controller, pendingTools } = createFixture(streaming);

		await controller.handleEvent(messageUpdate(streaming));
		expect(pendingTools.size).toBe(2);
		expect(cardText(pendingTools, "write-1")).toContain("queued");
		expect(cardText(pendingTools, "write-1")).toContain("ecoport/search");
		expect(cardText(pendingTools, "write-2")).toContain("queued");
		expect(cardText(pendingTools, "write-2")).toContain("ecoport/scripts");

		await controller.handleEvent({ type: "message_end", message: streaming } as Extract<
			AgentSessionEvent,
			{ type: "message_end" }
		>);
		expect(cardText(pendingTools, "write-1")).toContain("queued");
		expect(cardText(pendingTools, "write-2")).toContain("queued");
		expect(controller.hasToolExecutionStarted("write-1")).toBe(false);
		expect(controller.hasToolExecutionStarted("write-2")).toBe(false);

		await controller.handleEvent(toolStart("write-1", "write", search.arguments));
		expect(controller.hasToolExecutionStarted("write-1")).toBe(true);
		expect(controller.hasToolExecutionStarted("write-2")).toBe(false);
		expect(cardText(pendingTools, "write-1")).not.toContain("queued");
		expect(cardText(pendingTools, "write-2")).toContain("queued");

		await controller.handleEvent(toolStart("write-2", "write", scripts.arguments));
		expect(controller.hasToolExecutionStarted("write-2")).toBe(true);
		expect(cardText(pendingTools, "write-2")).not.toContain("queued");
	});
});
