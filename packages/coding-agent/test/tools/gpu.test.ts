import { afterAll, describe, expect, it } from "bun:test";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { callSessionTool } from "@oh-my-soup/pi-coding-agent/eval/js/tool-bridge";
import { ExtensionRuntime } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/loader";
import { ExtensionRunner } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/runner";
import type { ExtensionApprovalPrompt } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/types";
import { ExtensionToolWrapper } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/wrapper";
import { ArtifactManager } from "@oh-my-soup/pi-coding-agent/session/artifacts";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import { createXdevState, type Tool, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { GpuKernelTool, GpuTool } from "@oh-my-soup/pi-coding-agent/tools/gpu";
import {
	cfgGpuEnabled,
	cfgGpuProgrammable,
	cfgGpuRequireApproval,
	cfgToolsApproval,
	cfgToolsApprovalMode,
} from "@oh-my-soup/pi-coding-agent/tools/settings";
import { dispatchXdevTool } from "@oh-my-soup/pi-coding-agent/tools/xdev";
import { isRecord, parseSpillUrl, TempDir } from "@oh-my-soup/pi-utils";
import { gpuClient } from "../../src/gpu/client";
import { createInMemoryAuthStorage } from "../helpers/agent-session-setup";

function toolSession(settings = Settings.isolated()): ToolSession {
	const session: ToolSession = {
		cwd: process.cwd(),
		hasUI: false,
		settings,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
	};
	const gpu: Tool = new GpuTool(session);
	session.getToolForEvalBridge = name => (name === gpu.name ? gpu : undefined);
	return session;
}

function json(text: unknown): Record<string, unknown> {
	if (typeof text !== "string") throw new Error("Expected JSON text from the eval bridge");
	const value: unknown = JSON.parse(text);
	if (!isRecord(value)) throw new Error("Expected a JSON object");
	return value;
}

afterAll(() => gpuClient.terminate());

describe("gpu", () => {
	it("delivers row-major worker results as JSON text through the eval bridge", async () => {
		const session = toolSession();
		const args = { op: "matmul", rows: 2, inner: 2, cols: 1, a: [1, 2, 3, 4], b: [5, 6], device: "cpu" };
		expect(json(await callSessionTool("gpu", args, { session }))).toEqual({ device: "cpu", values: [17, 39] });
		await expect(callSessionTool("gpu", { ...args, cols: 2 }, { session })).rejects.toThrow(/shape/);
		await expect(callSessionTool("gpu", { op: "sum", a: [1e50], device: "cpu" }, { session })).rejects.toThrow(
			/finite/,
		);
	}, 30_000);

	it("never accepts programs or file operands through the read-tier API", async () => {
		const session = toolSession();
		await expect(callSessionTool("gpu", { op: "kernel", a: [1], expression: "x" }, { session })).rejects.toThrow();
		await expect(callSessionTool("gpu", { op: "sum", a: "local://1.log" }, { session })).rejects.toThrow();
	});

	it("keeps previews distinct from complete values and publishes the full JSON in session storage", async () => {
		await using dir = await TempDir.create("gpu-results-");
		const session = toolSession();
		const artifacts = new ArtifactManager(dir.absolute(), null);
		session.allocateOutputArtifact = () => artifacts.allocatePath();
		const a = Array.from({ length: 257 }, (_, i) => i - 100);
		const values = a.map(x => x * x);
		const args = { op: "mul", a, b: a, device: "cpu" };
		const result = json(await callSessionTool("gpu", args, { session }));
		expect(result).toEqual({
			device: "cpu",
			count: a.length,
			preview: values.slice(0, 64),
			artifact: expect.stringMatching(/^local:\/\/\d+\.log$/),
		});
		const file = await artifacts.getPath(String(parseSpillUrl(String(result.artifact))));
		if (!file) throw new Error("Missing GPU artifact");
		expect(await Bun.file(file).json()).toEqual({ device: "cpu", values });
		delete session.allocateOutputArtifact;
		await expect(callSessionTool("gpu", args, { session })).rejects.toThrow(/artifact storage/);
	}, 30_000);

	it("rejects held tools after live toggle or policy changes, including status and warm", async () => {
		const session = toolSession();
		const gpu = new GpuTool(session);
		expect(GpuKernelTool.createIf(session)).toBeNull();
		cfgGpuProgrammable.set(session.settings, true);
		const kernel = GpuKernelTool.createIf(session)!;
		const args = { a: [2], expression: "x + 1", device: "cpu" as const };
		await expect(kernel.execute("unwrapped", args)).rejects.toThrow(/interactive approval/);
		cfgGpuProgrammable.set(session.settings, false);
		await expect(kernel.execute("off", args)).rejects.toThrow(/gpu\.programmable/);
		cfgGpuProgrammable.set(session.settings, true);
		cfgToolsApproval.set(session.settings, { gpu: "deny" });
		await expect(gpu.execute("denied", { op: "status" })).rejects.toThrow(/policy/);
		cfgGpuEnabled.set(session.settings, false);
		expect(GpuKernelTool.createIf(session)).toBeNull();
		await expect(gpu.execute("off", { op: "warm" })).rejects.toThrow(/gpu\.enabled/);
		await expect(kernel.execute("off", args)).rejects.toThrow(/gpu\.enabled/);
	});
});

describe("gpu_kernel", () => {
	it("asks on every mounted and eval call despite yolo, cached mode or allow; deny wins", async () => {
		const settings = Settings.isolated({ "gpu.programmable": true, "tools.approval": { gpu_kernel: "allow" } });
		const session = toolSession(settings);
		const auth = createInMemoryAuthStorage();
		try {
			const manager = SessionManager.inMemory(session.cwd);
			const registry = new ModelRegistry(auth);
			const runner = new ExtensionRunner(
				[],
				new ExtensionRuntime(),
				session.cwd,
				manager,
				registry,
				undefined,
				settings,
			);
			const raw = GpuKernelTool.createIf(session)!;
			const kernel = new ExtensionToolWrapper<typeof raw.parameters>(raw, runner);
			const tools = new Map<string, Tool>([[kernel.name, kernel]]);
			session.getToolForEvalBridge = name => tools.get(name);
			const state = createXdevState(session, tools, new Set(tools.keys()), new Set(tools.keys()));
			const args = { expression: "x * y + i + n", a: [2, 3], b: [4, 5], device: "cpu" };
			const evaluate = () => callSessionTool(kernel.name, args, { session });
			await expect(evaluate()).rejects.toThrow(/approval/i);
			cfgGpuRequireApproval.override(settings, false);
			expect(json(await evaluate())).toEqual({ device: "cpu", values: [10, 18] });
			cfgToolsApproval.override(settings, { gpu_kernel: "prompt" });
			await expect(evaluate()).rejects.toThrow(/approval/i);
			cfgToolsApproval.override(settings, { gpu_kernel: "allow" });
			cfgGpuRequireApproval.override(settings, true);

			const prompts: ExtensionApprovalPrompt[] = [];
			let accept = true;
			const context = {
				sessionManager: manager,
				modelRegistry: registry,
				model: undefined,
				settings: session.settings,
				isIdle: () => true,
				hasQueuedMessages: () => false,
				abort: () => {},
				xdevPolicyKey: kernel.name,
				autoApprove: true,
			};
			runner.initialize(
				new ExtensionRuntime(),
				{
					getModel: () => context.model,
					isIdle: context.isIdle,
					hasPendingMessages: context.hasQueuedMessages,
					abort: context.abort,
					shutdown: () => {},
					getContextUsage: () => undefined,
					compact: async () => {},
					getSystemPrompt: () => [],
					getSkills: () => [],
					setSkillHidden: async () => {},
				},
				undefined,
				{
					...runner.getUIContext(),
					approve: async prompt => {
						prompts.push(prompt);
						return accept ? "once" : "deny";
					},
				},
			);
			const mounted = await dispatchXdevTool(
				state,
				kernel.name,
				JSON.stringify(args),
				"mounted",
				undefined,
				undefined,
				context,
			);
			expect(mounted.result.isError).not.toBe(true);
			const text = mounted.result.content.find(block => block.type === "text")?.text;
			expect(json(text)).toEqual({ device: "cpu", values: [10, 18] });
			expect(JSON.stringify(mounted.xdev)).not.toContain(args.expression);
			expect(prompts).toHaveLength(1);
			const invalid = { ...args, expression: '#include "secret.slang"' };
			await expect(callSessionTool(kernel.name, invalid, { session })).rejects.toThrow(/kernel token/);
			cfgToolsApprovalMode.set(session.settings, "always-ask-cached");
			expect(json(await evaluate())).toEqual({ device: "cpu", values: [10, 18] });
			accept = false;
			await expect(evaluate()).rejects.toThrow(/denied/i);
			cfgToolsApproval.override(session.settings, { gpu_kernel: "deny" });
			await expect(evaluate()).rejects.toThrow(/policy/i);
			expect(prompts).toHaveLength(4);
			expect(prompts[0]!.full).toContain(args.expression);
			for (const prompt of prompts) {
				expect(prompt.grants).toBeUndefined();
				expect(prompt.session).toBeUndefined();
				expect(prompt.full).not.toContain(JSON.stringify(args.a));
			}
		} finally {
			auth.close();
		}
	}, 30_000);
});
