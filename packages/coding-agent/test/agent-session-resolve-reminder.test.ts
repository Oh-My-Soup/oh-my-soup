import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import { type } from "@oh-my-soup/omstype";
import { type AgentTool, isSoftToolRequirement } from "@oh-my-soup/pi-agent-core";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import type { Tool, ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { REJECT_COMMAND_NAME, RESOLVE_COMMAND_NAME } from "@oh-my-soup/pi-coding-agent/tools/details/resolve";
import {
	dispatchResolutionDevice,
	queueResolveHandler,
	specialToolCommands,
} from "@oh-my-soup/pi-coding-agent/tools/resolve";
import { buildNamedToolChoice } from "@oh-my-soup/pi-coding-agent/utils/tool-choice";
import { Snowflake } from "@oh-my-soup/pi-utils";
import { type TestSessionOptions, useSessionHarness } from "./helpers/agent-session-8";

describe("AgentSession resolve reminder", () => {
	const harness = useSessionHarness();

	/**
	 * A file-backed session with one staged ast_edit preview. `xdev` (the default mount) resolves through
	 * `write xd://resolve`; `commands` mounts bash as a tool-command host; `none` has neither mount.
	 */
	async function setup(mount: "xdev" | "commands" | "none" = "xdev") {
		const toolCommands = mount === "commands";
		// The mount's host tool: `bash` carries tool commands, `write` carries `xd://` devices.
		const hostName = toolCommands ? "bash" : "write";
		const host: AgentTool = {
			name: hostName,
			label: hostName,
			description: `Mock ${hostName} tool`,
			parameters: type("object"),
			execute: async () => ({ content: [{ type: "text", text: "ok" }] }),
		};
		const toolRegistry = new Map([[host.name, host]]);
		const mountState = {
			tools: toolRegistry,
			mountedNames: new Set<string>(),
			builtInNames: new Set([hostName]),
			isActive: (name: string) => mount !== "none" && name === hostName,
		};
		const config: TestSessionOptions["config"] =
			mount === "commands"
				? { toolRegistry, builtInToolNames: ["bash"], toolCommands: mountState }
				: mount === "xdev"
					? { toolRegistry, builtInToolNames: ["write"], xdev: mountState }
					: {};
		const { session } = harness.create({
			settings: mount === "xdev" ? {} : { "tools.xdev": false, "tools.commands": toolCommands },
			sessionManager: SessionManager.create(harness.cwd, path.join(harness.cwd, "sessions")),
			tools: mount === "none" ? undefined : [host],
			config,
		});
		if (mount !== "none") await session.setActiveToolsByName([hostName]);
		const toolSession = {
			settings: session.settings,
			getToolChoiceQueue: () => session.toolChoiceQueue,
			buildToolChoice: (name: string) => buildNamedToolChoice(name, session.model!),
			peekQueueInvoker: () => session.peekQueueInvoker(),
			peekPendingInvoker: () => session.peekPendingInvoker(),
			clearPendingInvokers: () => session.clearPendingInvokers(),
			peekPlanProposalHandler: () => session.peekPlanProposalHandler(),
		} as unknown as ToolSession;
		let applyRuns = 0;
		queueResolveHandler(toolSession, {
			label: "AST Edit: 1 replacement in 1 file",
			sourceToolName: "ast_edit",
			apply: async () => {
				applyRuns++;
				return { content: [{ type: "text", text: "Applied" }] };
			},
		});
		return { session, toolSession, applyRuns: () => applyRuns };
	}

	function command(toolSession: ToolSession, name: string): Tool {
		const tool = specialToolCommands(toolSession).find(candidate => candidate.name === name);
		if (!tool) throw new Error(`Missing ${name} tool command`);
		return tool;
	}

	it("delivers the resolve reminder via a non-forcing soft requirement on the xd:// write transport", async () => {
		const { session } = await setup();
		expect(session.toolChoiceQueue.nextToolChoice()).toBeUndefined();

		const directive = session.nextToolChoiceDirective();
		if (!isSoftToolRequirement(directive)) throw new Error("expected soft requirement");
		expect(directive.toolName).toBe("write");
		expect(directive.satisfies?.({ name: "write", arguments: { path: "xd://resolve" } })).toBe(true);
		expect(directive.satisfies?.({ name: "write", arguments: { path: "xd://reject" } })).toBe(true);
		expect(directive.satisfies?.({ name: "write", arguments: { path: "/tmp/out.md" } })).toBe(false);
		expect(directive.reminder[0]).toMatchObject({ role: "custom", customType: "resolve-reminder" });
		expect(session.agent.peekSteeringQueue()).toHaveLength(0);
	});

	it("queues the resolve reminder as a non-forcing soft requirement falling back to reject", async () => {
		const { session } = await setup("none");
		expect(session.toolChoiceQueue.nextToolChoice()).toBeUndefined();

		const directive = session.nextToolChoiceDirective();
		if (!isSoftToolRequirement(directive)) throw new Error("expected soft requirement");
		// No bash tool in this session, so a non-compliant turn falls back to the recoverable `reject`.
		expect(directive.toolName).toBe(REJECT_COMMAND_NAME);
		expect(directive.satisfies?.({ name: RESOLVE_COMMAND_NAME })).toBe(true);
		expect(directive.satisfies?.({ name: "bash", arguments: { command: "resolve looks right" } })).toBe(true);
		expect(directive.satisfies?.({ name: "bash", arguments: { command: "reject wrong" } })).toBe(true);
		expect(directive.satisfies?.({ name: "bash", arguments: { command: "echo resolve" } })).toBe(false);
		expect(directive.satisfies?.({ name: "write", arguments: { path: "/tmp/out.md" } })).toBe(false);
		expect(directive.reminder[0]).toMatchObject({ role: "custom", customType: "resolve-reminder" });
		expect(session.agent.peekSteeringQueue()).toHaveLength(0);
	});

	it("escalates to bash under tool commands and explains bash calls that do not finalize", async () => {
		const { session } = await setup("commands");
		const directive = session.nextToolChoiceDirective();
		if (!isSoftToolRequirement(directive)) throw new Error("expected soft requirement");
		expect(directive.toolName).toBe("bash");
		expect(directive.satisfies?.({ name: "bash", arguments: { command: "resolve looks right" } })).toBe(true);

		// Calls `bash`, the required tool, but runs `ast_edit` with `resolve` as its argument.
		const call = { name: "bash", arguments: { command: 'ast_edit resolve "looks right"' } };
		expect(directive.satisfies?.(call)).toBe(false);
		const notice = directive.unsatisfiedNotice?.(call) ?? "";
		expect(notice).toContain("runs `ast_edit`");
		expect(notice).toMatch(/`resolve "/);
		expect(notice).toMatch(/`reject "/);

		// `resolve` behind a `cd` prefix is not the leading command, so it finalizes nothing either.
		const prefixed = { name: "bash", arguments: { command: 'cd /repo && resolve "looks right"' } };
		expect(directive.satisfies?.(prefixed)).toBe(false);
		expect(directive.unsatisfiedNotice?.(prefixed)).toContain("with nothing before it");
	});

	it.each(["new", "switch", "branch"] as const)(
		"clears a staged preview after a successful %s session boundary",
		async transition => {
			const { session } = await setup();
			expect(isSoftToolRequirement(session.nextToolChoiceDirective())).toBe(true);

			if (transition === "new") {
				expect(await session.newSession()).toBe(true);
			} else if (transition === "branch") {
				session.sessionManager.appendMessage({ role: "user", content: "seed", timestamp: Date.now() });
				const [target] = session.getUserMessagesForBranching();
				expect((await session.branch(target!.entryId)).cancelled).toBe(false);
			} else {
				const id = `target-${Snowflake.next()}`;
				const targetPath = path.join(harness.cwd, `${id}.jsonl`);
				const header = { type: "session", version: 3, id, timestamp: new Date().toISOString(), cwd: harness.cwd };
				await Bun.write(targetPath, `${JSON.stringify(header)}\n`);
				expect(await session.switchSession(targetPath)).toBe(true);
			}

			expect(session.peekPendingInvoker()).toBeUndefined();
			expect(session.nextToolChoiceDirective()).toBeUndefined();
		},
	);

	/** Resolve/reject through the `xd://` device (default mount) or the upstream tool command. */
	const dispatchers = {
		device: async (toolSession: ToolSession, action: "resolve" | "reject", reason: string) =>
			(await dispatchResolutionDevice(toolSession, action, reason)).result,
		command: (toolSession: ToolSession, action: "resolve" | "reject", reason: string) =>
			command(toolSession, action === "resolve" ? RESOLVE_COMMAND_NAME : REJECT_COMMAND_NAME).execute(
				`${action}-call`,
				{ reason },
			),
	};

	it.each(["device", "command"] as const)(
		"dispatches a staged preview through the production toolSession wiring and drains the gate (%s)",
		async via => {
			const { session, toolSession, applyRuns } = await setup();
			await dispatchers[via](toolSession, "resolve", "looks correct");
			expect(applyRuns()).toBe(1);
			expect(session.nextToolChoiceDirective()).toBeUndefined();
		},
	);

	it.each(["device", "command"] as const)(
		"drains a phantom pending gate when reject cannot dispatch (%s)",
		async via => {
			const { session, toolSession } = await setup();
			const facade = {
				...toolSession,
				peekQueueInvoker: () => undefined,
				peekPendingInvoker: () => undefined,
				peekPlanProposalHandler: () => undefined,
			} as ToolSession;

			const result = await dispatchers[via](facade, "reject", "drain stale gate");
			expect(result.isError ?? false).toBe(false);
			expect(session.nextToolChoiceDirective()).toBeUndefined();
		},
	);
});
