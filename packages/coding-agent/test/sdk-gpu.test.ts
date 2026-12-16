import { afterAll, afterEach, describe, expect, it } from "bun:test";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { ModelRegistry } from "@oh-my-soup/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { createAgentSession, type CreateAgentSessionOptions } from "@oh-my-soup/pi-coding-agent/sdk";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import {
	cfgGpuEnabled,
	cfgGpuProgrammable,
	cfgGpuRequireApproval,
	cfgToolsApproval,
} from "@oh-my-soup/pi-coding-agent/tools/settings";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";

describe("GPU tools in a live SDK session", () => {
	const dir = TempDir.createSync("@pi-sdk-gpu-");
	const authStorage = createInMemoryAuthStorage();
	const modelRegistry = new ModelRegistry(authStorage, dir.join("models.yml"));
	let active: AgentSession | undefined;

	afterEach(async () => {
		await active?.dispose();
		active = undefined;
	});
	afterAll(async () => {
		authStorage.close();
		await dir.remove();
	});

	async function start(
		settings: Settings,
		options: Pick<CreateAgentSessionOptions, "toolNames" | "toolAllowlist"> = {},
	) {
		const { session } = await createAgentSession({
			cwd: dir.path(),
			agentDir: dir.path(),
			modelRegistry,
			model: getBundledModel("openai", "gpt-4o-mini"),
			sessionManager: SessionManager.inMemory(dir.path()),
			settings,
			disableExtensionDiscovery: true,
			enableMCP: false,
			enableLsp: false,
			skipPythonPreflight: true,
			skills: [],
			contextFiles: [],
			promptTemplates: [],
			slashCommands: [],
			rules: [],
			workspaceTree: { rootPath: dir.path(), rendered: "", truncated: false, totalLines: 0, agentsMdFiles: [] },
			...options,
		});
		active = session;
		return session;
	}

	// Let the coalesced settings watch enqueue reconciliation before sampling the live registry.
	async function gpuTools(session: AgentSession) {
		await Promise.resolve();
		const gpu = (name: string): boolean => name === "gpu" || name === "gpu_kernel";
		return session.runToolRegistryMutation(async () => ({
			direct: session.getActiveToolNames().filter(gpu),
			mounted: session.getMountedXdevToolNames().filter(gpu),
			eval: session.getEvalBridgeToolNames().filter(gpu),
		}));
	}

	it("mounts math by default, refreshes both bridges and revokes held tools on opt-out", async () => {
		const settings = Settings.isolated();
		const session = await start(settings);
		const mathOnly = { direct: [], mounted: ["gpu"], eval: ["gpu"] };
		expect(await gpuTools(session)).toEqual(mathOnly);
		const write = session.getToolByName("write")!;
		const math = session.getToolForEvalBridge("gpu")!;
		const request = { path: "xd://gpu", content: JSON.stringify({ op: "sum", a: [3, 5], device: "cpu" }) };
		const result = await write.execute("sum", request);
		const text = result.content.find(block => block.type === "text")?.text;
		expect(JSON.parse(text!)).toEqual({ device: "cpu", values: [8] });

		cfgGpuProgrammable.set(settings, true);
		expect(await gpuTools(session)).toEqual({
			direct: [],
			mounted: ["gpu", "gpu_kernel"],
			eval: ["gpu", "gpu_kernel"],
		});
		cfgGpuEnabled.set(settings, false);
		expect(await gpuTools(session)).toEqual({ direct: [], mounted: [], eval: [] });
		expect(session.getToolForEvalBridge("gpu_kernel")).toBeUndefined();
		await expect(math.execute("held", { op: "status" })).rejects.toThrow(/disabled/);
		expect((await write.execute("revoked", request)).isError).toBe(true);

		cfgGpuEnabled.set(settings, true);
		cfgGpuProgrammable.set(settings, false);
		expect(await gpuTools(session)).toEqual(mathOnly);
	}, 30_000);

	it("honors an initial opt-out and restores only explicitly requested tools", async () => {
		const settings = Settings.isolated({ "gpu.enabled": false, "gpu.programmable": true });
		const session = await start(settings, { toolNames: ["read", "gpu"] });
		expect(await gpuTools(session)).toEqual({ direct: [], mounted: [], eval: [] });
		cfgGpuEnabled.override(settings, true);
		expect(await gpuTools(session)).toEqual({ direct: ["gpu"], mounted: [], eval: ["gpu"] });
	});

	it("never adds kernel execution to a math-only capability grant", async () => {
		const settings = Settings.isolated();
		const session = await start(settings, { toolAllowlist: ["read", "write", "gpu"] });
		cfgGpuProgrammable.set(settings, true);
		expect(await gpuTools(session)).toEqual({ direct: [], mounted: ["gpu"], eval: ["gpu"] });
		expect(session.getToolByName("xd://gpu_kernel")).toBeUndefined();
	});

	it("requires fresh ACP permission through eval and xd even under explicit yolo, and deny wins", async () => {
		const settings = Settings.isolated({
			"gpu.programmable": true,
			"tools.approvalMode": "yolo",
			"tools.approval": { gpu_kernel: "allow" },
			"eval.autoBackground.enabled": false,
		});
		const session = await start(settings);
		const requests: string[][] = [];
		session.setClientBridge({
			capabilities: { requestPermission: true },
			async requestPermission(call, options) {
				requests.push([call.toolName, ...options.map(option => option.kind)]);
				return { outcome: "selected", optionId: requests.length === 1 ? "allow_once" : "reject_once" };
			},
		});
		const args = { expression: "x*x", a: [4, 7], device: "cpu" };
		const result = await session.getToolByName("eval")!.execute("approved", {
			language: "js",
			code: `print(JSON.parse(await tool.gpu_kernel(${JSON.stringify(args)})).values.join(","))`,
		});
		expect(result.content.find(block => block.type === "text")?.text).toContain("16,49");
		const rejected = await session.getToolByName("write")!.execute("rejected", {
			path: "xd://gpu_kernel",
			content: JSON.stringify(args),
		});
		expect(rejected.isError).toBe(true);
		cfgGpuRequireApproval.override(settings, false);
		const allowed = await session.getToolByName("write")!.execute("allowed", {
			path: "xd://gpu_kernel",
			content: JSON.stringify(args),
		});
		expect(JSON.parse(allowed.content.find(block => block.type === "text")!.text).values).toEqual([16, 49]);
		cfgToolsApproval.override(settings, { gpu_kernel: "deny" });
		await expect(session.getToolForEvalBridge("gpu_kernel")!.execute("denied", args)).rejects.toThrow(
			/blocked by user policy/,
		);
		const choices = ["gpu_kernel", "allow_once", "reject_once"];
		expect(requests).toEqual([choices, choices]);
	}, 30_000);
});
