import { afterEach, describe, expect, it } from "bun:test";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { parseArgs } from "@oh-my-soup/pi-coding-agent/cli/args";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { clearOmsExtensionCliRoots } from "@oh-my-soup/pi-coding-agent/discovery/oms-extension-roots";
import { runRootCommand } from "@oh-my-soup/pi-coding-agent/main";
import { type CreateAgentSessionOptions, createAgentSession } from "@oh-my-soup/pi-coding-agent/sdk";
import { TempDir } from "@oh-my-soup/pi-utils";
import { createInMemoryAuthStorage } from "./helpers/agent-session-setup";

const STOP = "stop after the first session";

// `runRootCommand` registers the CLI's extension roots (`--no-extensions` → explicit-only) process-wide.
afterEach(() => clearOmsExtensionCliRoots());

/**
 * Runs startup for `argv` with `settings` configured, hands the first session's options to `onSession`, then stops
 * before the run.
 */
async function runStartup(
	argv: string[],
	settings: Readonly<Record<string, unknown>>,
	onSession: (options: CreateAgentSessionOptions) => Promise<void>,
): Promise<void> {
	const authStorage = createInMemoryAuthStorage();
	const parsed = parseArgs(argv);
	// Keep startup in memory: a persistent manager would leave a draft ownership claim behind.
	Object.assign(parsed, { noExtensions: true, noSkills: true, noRules: true, noLsp: true, noSession: true });
	try {
		await expect(
			runRootCommand(parsed, argv, {
				discoverAuthStorage: async () => authStorage,
				settings: Settings.isolated({ "marketplace.autoUpdate": "off", ...settings }),
				createAgentSession: async (options = {}) => {
					await onSession(options);
					throw new Error(STOP);
				},
			}),
		).rejects.toThrow(STOP);
	} finally {
		authStorage.close();
	}
}

/**
 * Creates the first session from the options startup built for `argv` with `settings` configured; returns every tool
 * name the model can reach.
 */
async function startupToolNames(argv: string[], settings: Readonly<Record<string, unknown>> = {}): Promise<string[]> {
	using agentDir = TempDir.createSync("oms-headless-tools-");
	let toolNames: string[] | undefined;
	await runStartup(argv, settings, async options => {
		const { session } = await createAgentSession({
			...options,
			agentDir: agentDir.path(),
			model: getBundledModel("openai", "gpt-4o-mini"),
			contextFiles: [],
			enableMCP: false,
			skipPythonPreflight: true,
		});
		try {
			toolNames = session.getEnabledToolNames();
		} finally {
			await session.dispose();
		}
	});
	if (!toolNames) throw new Error("Expected startup to create a session");
	return toolNames;
}

describe("print mode tool surface", () => {
	it("keeps todo in print runs like every other mode", async () => {
		expect(await startupToolNames(["-p", "hi"])).toContain("todo");
		expect(await startupToolNames(["--mode", "json", "hi"])).toContain("todo");
	}, 60_000);
});
