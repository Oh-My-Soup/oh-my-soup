import { afterEach, beforeEach, describe, expect, it, vi } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { stripVTControlCharacters } from "node:util";
import { ThinkingLevel } from "@oh-my-soup/pi-agent-core";
import { buildModel } from "@oh-my-soup/pi-catalog/build";
import { getSupportedEfforts } from "@oh-my-soup/pi-catalog/model-thinking";
import { getBundledModel } from "@oh-my-soup/pi-catalog/models";
import { MODEL_ROLE_IDS } from "@oh-my-soup/pi-coding-agent/config/model-roles";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { AgentStorage } from "@oh-my-soup/pi-coding-agent/session/agent-storage";
import { cfgDefaultThinkingLevel, cfgRetryFallbackChains } from "@oh-my-soup/pi-coding-agent/session/settings";
import { SelectorController } from "@oh-my-soup/pi-coding-agent/modes/controllers/selector-controller";
import { setCurrentTheme } from "@oh-my-soup/pi-tui/theme/runtime";
import { getThemeByName } from "@oh-my-soup/pi-coding-agent/ui/theme/service";
import { feedback } from "@oh-my-soup/pi-coding-agent/modes/view-model/chrome/status-notice";
import { decodeKey } from "@oh-my-soup/pi-tui/driver/input/keys";
import type { ResolvedRoleModel } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { AUTO_THINKING } from "@oh-my-soup/pi-coding-agent/thinking/levels";
import { removeSyncWithRetries, Snowflake } from "@oh-my-soup/pi-utils";
import {
	attachTerminal,
	type ContextOverrides,
	createInteractiveModeContext,
} from "./helpers/interactive-mode-context";
import { beginSettingsTest, restoreSettingsTestState, type SettingsTestState } from "./helpers/settings-test-state";

let settingsState: SettingsTestState | undefined;

/** A model selector the controller opened on an in-memory terminal, driven by raw key bytes. */
interface SelectorTerminal {
	handleInput(data: string): void;
	render(width: number): string[];
	dispose(): void;
}

const ROWS = 40;

/**
 * Open the model selector (the hub, or the session-only picker with `temporaryOnly`) through a
 * real `SelectorController` over a context whose shell runs on an in-memory terminal.
 */
function openSelector(overrides: Record<string, unknown>, options?: { temporaryOnly?: boolean }): SelectorTerminal {
	const ctx = createInteractiveModeContext(overrides as ContextOverrides);
	const term = attachTerminal(ctx, { columns: 220, rows: ROWS });
	new SelectorController(ctx).showModelSelector(options);
	if (!ctx.shell.overlays.open()) throw new Error("Expected the model selector overlay to be shown");
	return {
		handleInput(raw) {
			if (!raw.startsWith("\x1b") && [...raw].length > 1) {
				term.type(raw);
				return;
			}
			const key = decodeKey(raw, { kitty: true, backspaceIsCtrl: false });
			if (!key) throw new Error(`undecodable key ${JSON.stringify(raw)}`);
			term.press(key.id, { text: key.text, kind: key.kind });
		},
		render(width) {
			term.resize(width, ROWS);
			term.render();
			return [...(term.fullscreen() ?? term.rows())];
		},
		dispose() {
			ctx.shell.overlays.closeAll();
			term.dispose();
		},
	};
}

beforeEach(async () => {
	settingsState = beginSettingsTest();
	await Settings.init({ inMemory: true });
});

afterEach(() => {
	restoreSettingsTestState(settingsState);
	settingsState = undefined;
});

describe("selector setting side effects", () => {
	it("clears stale default role thinking when auto is selected", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const previousModel = getBundledModel("openai", "gpt-5.5");
		const nextModel = getBundledModel("openai", "gpt-5.6");
		if (!previousModel || !nextModel) throw new Error("Expected bundled OpenAI models for selector test");

		const settings = Settings.isolated({
			defaultThinkingLevel: ThinkingLevel.High,
			modelRoles: { default: `${previousModel.provider}/${previousModel.id}:high` },
		});
		const setModel = vi.fn(async () => ({ switched: true }));
		const assignmentApplied = Promise.withResolvers<void>();
		const autoApplied = Promise.withResolvers<void>();
		const setThinkingLevel = vi.fn((level: ThinkingLevel | typeof AUTO_THINKING, persist: boolean) => {
			if (level === AUTO_THINKING && persist) {
				cfgDefaultThinkingLevel.set(settings, level);
				autoApplied.resolve();
			}
		});
		const hub = openSelector({
			settings,
			session: {
				model: nextModel,
				modelRegistry: {
					getAll: () => [previousModel, nextModel],
					getAvailable: () => [previousModel, nextModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				// Qualified selectors resolve exactly: the old role must remain in
				// scope for its explicit high thinking level to be carried forward.
				scopedModels: [{ model: previousModel }, { model: nextModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel,
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus: vi.fn(() => assignmentApplied.resolve()),
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows.
			hub.handleInput("\n"); // Assign DEFAULT.
			for (const ch of nextModel.id) hub.handleInput(ch);
			hub.handleInput("\n"); // Pick the replacement, preserving high thinking.
			await assignmentApplied.promise;
			await Promise.resolve();
			expect(setModel).toHaveBeenLastCalledWith(
				nextModel,
				"default",
				expect.objectContaining({ thinkingLevel: ThinkingLevel.High, persist: true }),
			);

			const levels = [ThinkingLevel.Inherit, ThinkingLevel.Off, AUTO_THINKING, ...getSupportedEfforts(nextModel)];
			const highIndex = levels.indexOf(ThinkingLevel.High);
			const autoIndex = levels.indexOf(AUTO_THINKING);
			if (highIndex < autoIndex) throw new Error("Expected auto before high in the thinking strip");
			for (let i = autoIndex; i < highIndex; i++) hub.handleInput("\x1b[D");
			hub.handleInput("\n");
			await autoApplied.promise;

			expect(setModel).toHaveBeenLastCalledWith(
				nextModel,
				"default",
				expect.objectContaining({
					thinkingLevel: ThinkingLevel.Inherit,
					persist: true,
				}),
			);
			expect(setThinkingLevel).toHaveBeenLastCalledWith(AUTO_THINKING, true);
		} finally {
			hub.dispose();
		}
	});
	it("keeps non-default auto thinking on the role without changing the active session", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const activeModel = getBundledModel("openai", "gpt-5.5");
		const taskModel = getBundledModel("openai-codex", "gpt-5.6-sol");
		if (!activeModel || !taskModel) throw new Error("Expected bundled active and task models for selector test");

		const activeSelector = `${activeModel.provider}/${activeModel.id}`;
		const taskSelector = `${taskModel.provider}/${taskModel.id}`;
		const settings = Settings.isolated({
			defaultThinkingLevel: ThinkingLevel.High,
			modelRoles: {
				default: activeSelector,
				task: `${taskSelector}:max`,
			},
		});
		const setThinkingLevel = vi.fn();
		const assignmentApplied = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.startsWith("TASK model:")) assignmentApplied.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: activeModel,
				modelRegistry: {
					getAll: () => [activeModel, taskModel],
					getAvailable: () => [activeModel, taskModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: activeModel }, { model: taskModel }],
				getContextUsage: () => undefined,
				setThinkingLevel,
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows.
			const taskOffset = MODEL_ROLE_IDS.indexOf("task") - MODEL_ROLE_IDS.indexOf("default");
			for (let i = 0; i < taskOffset; i++) hub.handleInput("\x1b[B"); // Default → task.
			hub.handleInput("t");

			const levels = [ThinkingLevel.Inherit, ThinkingLevel.Off, AUTO_THINKING, ...getSupportedEfforts(taskModel)];
			const autoIndex = levels.indexOf(AUTO_THINKING);
			const maxIndex = levels.indexOf(ThinkingLevel.Max);
			if (maxIndex < autoIndex) throw new Error("Expected task model to support max thinking");
			for (let i = autoIndex; i < maxIndex; i++) hub.handleInput("\x1b[D");
			hub.handleInput("\n");
			await assignmentApplied.promise;

			expect(settings.getModelRole("task")).toBe(`${taskSelector}:auto`);
			expect(cfgDefaultThinkingLevel.get(settings)).toBe(ThinkingLevel.High);
			expect(setThinkingLevel).not.toHaveBeenCalled();
			const lines = hub.render(220).map(line => stripVTControlCharacters(line));
			const defaultRow = lines.find(line => line.includes("DEFAULT"));
			const taskRow = lines.find(line => line.includes("TASK"));
			expect(defaultRow).toContain("high");
			expect(defaultRow).not.toContain("auto");
			expect(taskRow).toContain("auto");
			expect(taskRow).not.toContain("max");
		} finally {
			hub.dispose();
		}
	});
	it("routes project default assignments without persisting the global role", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const model = getBundledModel("openai", "gpt-5.6");
		if (!model) throw new Error("Expected bundled OpenAI model for selector test");
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		const setModel = vi.fn(async () => ({ switched: true }));
		const assignmentApplied = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.startsWith("Project default model:")) assignmentApplied.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model,
				modelRegistry: {
					getAll: () => [model],
					getAvailable: () => [model],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows.
			hub.handleInput("\n"); // Assign DEFAULT.
			hub.handleInput("\n"); // Sidebar → model list.
			hub.handleInput("\n"); // Pick the scoped model.
			hub.handleInput("\n"); // Save the assignment to the project.
			await assignmentApplied.promise;

			expect(setModel).toHaveBeenCalledWith(
				model,
				"default",
				expect.objectContaining({
					thinkingLevel: ThinkingLevel.Inherit,
					persist: false,
				}),
			);
			expect(settings.getProjectModelRole("default")).toBe(`${model.provider}/${model.id}`);
			expect(settings.getGlobalModelRole("default")).toBeUndefined();
			expect(showStatus).toHaveBeenCalledWith(
				`Project default model: ${model.provider}/${model.id}`,
				feedback.state,
			);
		} finally {
			hub.dispose();
		}
	});

	it("edits a shadowed global default without switching the live project session", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", projectSelector);
		const setModel = vi.fn(async () => ({ switched: true }));
		const assignmentApplied = Promise.withResolvers<void>();
		const capturedRuntimeAssignmentApplied = Promise.withResolvers<void>();
		let globalStatusCount = 0;
		const showStatus = vi.fn((message: string) => {
			if (!message.startsWith("Global default model:")) return;
			globalStatusCount++;
			if (globalStatusCount === 1) assignmentApplied.resolve();
			if (globalStatusCount === 2) capturedRuntimeAssignmentApplied.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows.
			hub.handleInput("\n"); // Assign DEFAULT.
			hub.handleInput("\x1b[B"); // Effective project model → new global fallback.
			hub.handleInput("\n"); // Pick the global fallback model.
			hub.handleInput("\x1b[B"); // Project scope → global scope.
			hub.handleInput("\n");
			await assignmentApplied.promise;
			await Promise.resolve();

			expect(setModel).not.toHaveBeenCalled();
			expect(settings.getGlobalModelRole("default")).toBe(globalSelector);
			expect(settings.getProjectModelRole("default")).toBe(projectSelector);

			settings.overrideModelRoles({ default: globalSelector });
			settings.setProjectModelRole("default", projectSelector);
			expect(settings.getModelRoleProvenance("default")).toBe("runtime");
			expect(settings.isProjectModelRoleRuntimeOverrideActive("default")).toBe(true);

			hub.handleInput("\x1b"); // Thinking strip → Roles.
			hub.handleInput("\n"); // Assign DEFAULT again.
			hub.handleInput("\x1b[B"); // Effective project model → new global fallback.
			hub.handleInput("\n"); // Pick the global fallback model.
			hub.handleInput("\x1b[B"); // Project scope → global scope.
			hub.handleInput("\n");
			await capturedRuntimeAssignmentApplied.promise;
			await Promise.resolve();

			expect(setModel).not.toHaveBeenCalled();
			expect(settings.getGlobalModelRole("default")).toBe(globalSelector);
			expect(settings.getModelRole("default")).toBe(projectSelector);
		} finally {
			hub.dispose();
		}
	});

	it("switches the live session when a global edit replaces a runtime override in project mode", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", projectSelector);
		// Simulate a CLI --model override: runtime override distinct from the project value.
		settings.overrideModelRoles({ default: `anthropic/claude-sonnet-4-5` });
		const setModel = vi.fn(async () => ({ switched: true }));
		const assignmentApplied = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.startsWith("Global default model:")) assignmentApplied.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows.
			hub.handleInput("\n"); // Assign DEFAULT.
			hub.handleInput(globalModel.id); // Search the new global fallback (the unlisted runtime model leaves the cursor on the first row).
			hub.handleInput("\n"); // Pick the global fallback model.
			hub.handleInput("\x1b[B"); // Project scope → global scope.
			hub.handleInput("\n");
			await assignmentApplied.promise;

			// The runtime override makes the global edit effective, so the live
			// session must switch to the newly assigned global model.
			expect(setModel).toHaveBeenCalledWith(globalModel, "default", expect.objectContaining({ persist: true }));
			expect(settings.getProjectModelRole("default")).toBe(projectSelector);
		} finally {
			hub.dispose();
		}
	});

	it("switches a global edit when a byte-identical startup runtime override shadows the project default", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const testDir = path.join(os.tmpdir(), `selector-runtime-identical-${Snowflake.next()}`);
		const projectDir = path.join(testDir, "project");
		fs.mkdirSync(path.join(projectDir, ".oms"), { recursive: true });
		fs.writeFileSync(path.join(projectDir, ".oms", "config.yml"), `modelRoles:\n  default: ${projectSelector}\n`);

		try {
			const settings = await Settings.loadIsolated({
				cwd: projectDir,
				agentDir: testDir,
				inMemory: true,
				overrides: {
					modelRoleStorage: "project",
					modelRoles: { default: projectSelector },
				},
			});
			expect(settings.getProjectModelRole("default")).toBe(projectSelector);
			expect(settings.getModelRole("default")).toBe(projectSelector);
			expect(settings.getModelRoleProvenance("default")).toBe("runtime");

			let liveModel = projectModel;
			const setModel = vi.fn(async () => {
				liveModel = globalModel;
				settings.setModelRole("default", globalSelector);
				return { switched: true };
			});
			const assignmentApplied = Promise.withResolvers<void>();
			const showStatus = vi.fn((message: string) => {
				if (message.startsWith("Global default model:")) assignmentApplied.resolve();
			});
			const hub = openSelector({
				settings,
				session: {
					model: liveModel,
					modelRegistry: {
						getAll: () => [projectModel, globalModel],
						getAvailable: () => [projectModel, globalModel],
						getError: () => undefined,
						refresh: async () => {},
						refreshProvider: async () => {},
						getDiscoverableProviders: () => [],
						getProviderDiscoveryState: () => undefined,
						authStorage: { hasAuth: () => false },
					},
					scopedModels: [{ model: projectModel }, { model: globalModel }],
					getContextUsage: () => undefined,
					setModel,
					setThinkingLevel: vi.fn(),
				},
				statusLine: { refresh: vi.fn() },
				updateEditorBorderColor: vi.fn(),
				showStatus,
				showError: vi.fn(),
			});
			try {
				hub.handleInput("\x1b[A"); // All models → Roles.
				hub.handleInput("\n"); // Enter the role rows.
				hub.handleInput("\n"); // Assign DEFAULT.
				hub.handleInput("\x1b[B"); // Effective project model → new global default.
				hub.handleInput("\n"); // Pick the global model.
				hub.handleInput("\x1b[B"); // Project scope → global scope.
				hub.handleInput("\n");
				await assignmentApplied.promise;

				expect(setModel).toHaveBeenCalledWith(globalModel, "default", expect.objectContaining({ persist: true }));
				expect(liveModel).toBe(globalModel);
				expect(settings.getGlobalModelRole("default")).toBe(globalSelector);
				expect(settings.getProjectModelRole("default")).toBe(projectSelector);
				expect(settings.getModelRole("default")).toBe(globalSelector);
				expect(settings.getModelRoleProvenance("default")).toBe("runtime");
			} finally {
				hub.dispose();
			}
		} finally {
			if (fs.existsSync(testDir)) removeSyncWithRetries(testDir);
		}
	});

	it("persists project and global defaults shadowed by a config overlay without switching", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const overlayModel = getBundledModel("openai", "gpt-5.5");
		const projectModel = getBundledModel("openai", "gpt-5.6");
		if (!overlayModel || !projectModel) throw new Error("Expected bundled OpenAI models for selector test");

		const overlaySelector = `${overlayModel.provider}/${overlayModel.id}`;
		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const testDir = path.join(os.tmpdir(), `selector-overlay-assignment-${Snowflake.next()}`);
		const projectDir = path.join(testDir, "project");
		const overlayPath = path.join(testDir, "overlay.yml");
		fs.mkdirSync(projectDir, { recursive: true });
		fs.writeFileSync(overlayPath, `modelRoles:\n  default: ${overlaySelector}\n`);

		let loadedSettings: Settings | undefined;
		try {
			const settings = await Settings.loadIsolated({
				cwd: projectDir,
				agentDir: testDir,
				configFiles: [overlayPath],
				overrides: { modelRoleStorage: "project" },
			});
			loadedSettings = settings;
			expect(settings.getModelRole("default")).toBe(overlaySelector);
			expect(settings.getModelRoleProvenance("default")).toBe("overlay");

			const setModel = vi.fn(async () => ({ switched: true }));
			const projectAssignmentApplied = Promise.withResolvers<void>();
			const autoApplied = Promise.withResolvers<void>();
			const globalAssignmentApplied = Promise.withResolvers<void>();
			const showStatus = vi.fn((message: string) => {
				if (message.startsWith("Project default model:")) projectAssignmentApplied.resolve();
				if (
					message.startsWith("Project default model:") &&
					cfgDefaultThinkingLevel.get(settings) === AUTO_THINKING
				) {
					autoApplied.resolve();
				}
				if (message.startsWith("Global default model:")) globalAssignmentApplied.resolve();
			});
			const hub = openSelector({
				settings,
				session: {
					model: overlayModel,
					modelRegistry: {
						getAll: () => [overlayModel, projectModel],
						getAvailable: () => [overlayModel, projectModel],
						getError: () => undefined,
						refresh: async () => {},
						refreshProvider: async () => {},
						getDiscoverableProviders: () => [],
						getProviderDiscoveryState: () => undefined,
						authStorage: { hasAuth: () => false },
					},
					scopedModels: [{ model: overlayModel }, { model: projectModel }],
					getContextUsage: () => undefined,
					setModel,
					setThinkingLevel: vi.fn(),
				},
				statusLine: { refresh: vi.fn() },
				updateEditorBorderColor: vi.fn(),
				showStatus,
				showError: vi.fn(),
			});
			try {
				hub.handleInput("\x1b[A"); // All models → Roles.
				hub.handleInput("\n"); // Enter the role rows.
				hub.handleInput("\n"); // Assign DEFAULT.
				hub.handleInput("\x1b[B"); // Overlay model → hidden project default.
				hub.handleInput("\n"); // Pick the project model.
				hub.handleInput("\n"); // Save to project scope.
				await projectAssignmentApplied.promise;
				await Promise.resolve();
				hub.handleInput("\x1b[C"); // Inherit → off.
				hub.handleInput("\x1b[C"); // Off → auto.
				hub.handleInput("\n");
				await autoApplied.promise;
				expect(cfgDefaultThinkingLevel.get(settings)).toBe(AUTO_THINKING);
				await settings.flush();

				expect(settings.getProjectModelRole("default")).toBe(projectSelector);
				expect(settings.getGlobalModelRole("default")).toBeUndefined();
				expect(settings.getModelRole("default")).toBe(overlaySelector);
				expect(settings.getModelRoleProvenance("default")).toBe("overlay");
				expect(await Bun.file(path.join(projectDir, ".oms", "config.yml")).text()).toContain(
					`default: ${projectSelector}`,
				);
				expect(setModel).not.toHaveBeenCalled();

				// Picking a thinking level closes the strip, so the role rows already hold the keys.
				hub.handleInput("\n"); // Assign DEFAULT again.
				hub.handleInput("\x1b[B"); // Overlay model → hidden project fallback.
				hub.handleInput("\n"); // Pick the current project fallback.
				hub.handleInput("\x1b[B"); // Project scope → global scope.
				hub.handleInput("\n"); // Save the hidden global fallback.
				await globalAssignmentApplied.promise;
				await Promise.resolve();

				expect(settings.getGlobalModelRole("default")).toBe(projectSelector);
				expect(settings.getModelRole("default")).toBe(overlaySelector);
				expect(settings.getModelRoleProvenance("default")).toBe("overlay");
				expect(setModel).not.toHaveBeenCalled();
			} finally {
				hub.dispose();
			}
		} finally {
			loadedSettings?.cancelPendingSaves();
			AgentStorage.close();
			if (fs.existsSync(testDir)) removeSyncWithRetries(testDir);
		}
	});

	it("switches the live default in global mode even when project settings retain an override", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const settings = Settings.isolated({});
		settings.setProjectModelRole("default", `${projectModel.provider}/${projectModel.id}`);
		const setModel = vi.fn(async () => ({ switched: true }));
		const assignmentApplied = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.startsWith("Default model:")) assignmentApplied.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\t"); // Sidebar → model list.
			hub.handleInput("\x1b[B"); // Effective project model → new global default.
			hub.handleInput("\n"); // Open the selected model's role strip.
			hub.handleInput("\n"); // Assign DEFAULT in global-only mode.
			await assignmentApplied.promise;

			expect(setModel).toHaveBeenCalledWith(globalModel, "default", expect.objectContaining({ persist: true }));
			expect(showStatus).toHaveBeenCalledWith(
				`Default model: ${globalModel.provider}/${globalModel.id}`,
				feedback.state,
			);
		} finally {
			hub.dispose();
		}
	});

	it("replaces malformed default retry fallback chains from the model selector action", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const settings = Settings.isolated({});
		cfgRetryFallbackChains.set(settings, { default: "not-an-array" } as unknown as Record<string, string[]>);
		const fallback = buildModel({
			id: "retry-fallback-model",
			name: "retry-fallback-model",
			api: "ollama-chat",
			baseUrl: "https://example.com",
			reasoning: false,
			provider: "test",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 128_000,
			maxTokens: 1024,
		});
		const showStatus = vi.fn();
		const showError = vi.fn();
		const hub = openSelector({
			settings,
			session: {
				model: undefined,
				modelRegistry: {
					getAll: () => [fallback],
					getAvailable: () => [fallback],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: fallback }],
				getContextUsage: () => undefined,
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError,
		});
		try {
			hub.handleInput("\n"); // Sidebar → model list.
			hub.handleInput("\n"); // Open the selected model's actions.
			const frame = stripVTControlCharacters(hub.render(220).join("\n"));
			expect(frame).toContain("retry-fallback");
			hub.handleInput("\x1b[D");
			hub.handleInput("\n");
			await Promise.resolve();

			expect(showError).not.toHaveBeenCalled();
			expect(cfgRetryFallbackChains.get(settings)).toEqual({ default: ["test/retry-fallback-model"] });
			expect(showStatus).toHaveBeenCalledWith("DEFAULT fallbacks: test/retry-fallback-model", feedback.state);
		} finally {
			hub.dispose();
		}
	});

	it("applies an @ quick role through the role-switch session API", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for quick-role picker test");
		setCurrentTheme(testTheme);

		const smol = buildModel({
			id: "smol-model",
			name: "smol-model",
			api: "ollama-chat",
			baseUrl: "https://example.com",
			reasoning: false,
			provider: "test",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 128_000,
			maxTokens: 1024,
		});
		const slow = buildModel({
			id: "slow-model",
			name: "slow-model",
			api: "ollama-chat",
			baseUrl: "https://example.com",
			reasoning: false,
			provider: "test",
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 128_000,
			maxTokens: 1024,
		});
		const quickRoles: ResolvedRoleModel[] = [
			{ role: "smol", model: smol, explicitThinkingLevel: false },
			{ role: "slow", model: slow, explicitThinkingLevel: false },
		];
		const applyRoleModel = vi.fn(async () => {});
		const setModelTemporary = vi.fn(async () => {});
		const cycleTrackShown = Promise.withResolvers<void>();
		const showModelCycleTrack = vi.fn(() => cycleTrackShown.resolve());
		const showError = vi.fn();
		const settings = Settings.isolated({ cycleOrder: ["smol", "slow"] });
		const session = {
			model: slow,
			modelRegistry: {
				getAll: () => [smol, slow],
				getAvailable: () => [smol, slow],
				getError: () => undefined,
				refresh: async () => {},
				refreshIfStale: async () => false,
			},
			scopedModels: [{ model: smol }, { model: slow }],
			getContextUsage: () => undefined,
			getRoleModelCycle: () => ({ models: quickRoles, currentIndex: 1 }),
			applyRoleModel,
			setModelTemporary,
		};
		const picker = openSelector(
			{
				settings,
				session,
				viewSession: session,
				statusLine: { refresh: vi.fn() },
				updateEditorBorderColor: vi.fn(),
				showModelCycleTrack,
				showError,
			},
			{ temporaryOnly: true },
		);
		try {
			picker.handleInput("@");
			picker.handleInput("\n");
			// Quick-role picks are queued behind any pick still applying.
			await cycleTrackShown.promise;
		} finally {
			picker.dispose();
		}

		expect(applyRoleModel).toHaveBeenCalledWith(quickRoles[1]);
		expect(setModelTemporary).not.toHaveBeenCalled();
		expect(showModelCycleTrack).toHaveBeenCalledTimes(1);
		expect(showError).not.toHaveBeenCalled();
	});

	it("switches the live session to the global default when the project default is unassigned", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", projectSelector);
		settings.setModelRole("default", globalSelector);

		const setModel = vi.fn(async () => ({ switched: true }));
		const setThinkingLevel = vi.fn();
		const statusInvalidate = vi.fn();
		const updateEditorBorderColor = vi.fn();
		const showError = vi.fn();
		const roleCleared = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.includes("role cleared")) roleCleared.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel,
			},
			statusLine: { refresh: statusInvalidate },
			updateEditorBorderColor,
			showStatus,
			showError,
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows (scope → list focus).
			hub.handleInput("\x7f"); // Backspace on DEFAULT to unassign.
			await roleCleared.promise;
			// The async setModel continuation needs a microtask to settle.
			await Promise.resolve();

			expect(settings.getProjectModelRole("default")).toBeUndefined();
			expect(settings.getGlobalModelRole("default")).toBe(globalSelector);
			expect(setModel).toHaveBeenCalledWith(globalModel, "default", expect.objectContaining({ persist: false }));
			expect(statusInvalidate).toHaveBeenCalled();
			expect(updateEditorBorderColor).toHaveBeenCalled();
			expect(showError).not.toHaveBeenCalled();
		} finally {
			hub.dispose();
		}
	});

	it("switches to the project default when clearing a runtime-backed global default", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		const runtimeModel = getBundledModel("openai", "gpt-5.1");
		if (!projectModel || !globalModel || !runtimeModel) {
			throw new Error("Expected bundled OpenAI models for selector test");
		}

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const runtimeSelector = `${runtimeModel.provider}/${runtimeModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", projectSelector);
		settings.setModelRole("default", globalSelector);
		settings.overrideModelRoles({ default: runtimeSelector });

		const switchCompleted = Promise.withResolvers<void>();
		const setModel = vi.fn(async () => {
			switchCompleted.resolve();
			return { switched: true };
		});
		const hub = openSelector({
			settings,
			session: {
				model: runtimeModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel, runtimeModel],
					getAvailable: () => [projectModel, globalModel, runtimeModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }, { model: runtimeModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus: vi.fn(),
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\t"); // Sidebar → model list.
			hub.handleInput(globalModel.id); // Search the global fallback below the runtime model.
			hub.handleInput("\n"); // Open scoped role chips.
			hub.handleInput("\x1b[C"); // Project default → global default.
			hub.handleInput("\n"); // Clear the global default.
			await switchCompleted.promise;

			expect(settings.getGlobalModelRole("default")).toBeUndefined();
			expect(settings.getProjectModelRole("default")).toBe(projectSelector);
			expect(settings.getModelRole("default")).toBe(projectSelector);
			expect(setModel).toHaveBeenCalledWith(projectModel, "default", expect.objectContaining({ persist: false }));
		} finally {
			hub.dispose();
		}
	});

	it("serializes a later default edit behind a pending cleared-project fallback", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", `${projectModel.provider}/${projectModel.id}`);
		settings.setModelRole("default", `${globalModel.provider}/${globalModel.id}`);

		const pendingFallback = Promise.withResolvers<{ switched: boolean }>();
		const supersedingEdit = Promise.withResolvers<{ switched: boolean }>();
		const supersedingEditStarted = Promise.withResolvers<void>();
		let setModelCallCount = 0;
		const setModel = vi.fn(() => {
			setModelCallCount++;
			if (setModelCallCount === 1) {
				return pendingFallback.promise;
			}
			supersedingEditStarted.resolve();
			return supersedingEdit.promise;
		});
		const roleCleared = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.includes("role cleared")) roleCleared.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows.
			hub.handleInput("\x7f"); // Clear project DEFAULT and begin its global fallback switch.
			await roleCleared.promise;

			expect(setModel).toHaveBeenCalledTimes(1);

			hub.handleInput("\n"); // Start a later DEFAULT assignment.
			hub.handleInput("\x1b[A"); // Global fallback → project model.
			hub.handleInput("\n"); // Pick the project model.
			hub.handleInput("\n"); // Start the project-scoped default edit.
			await Promise.resolve();

			expect(setModel).toHaveBeenCalledTimes(1);
			pendingFallback.resolve({ switched: false });
			await supersedingEditStarted.promise;
			expect(setModel).toHaveBeenCalledTimes(2);
			supersedingEdit.resolve({ switched: false });
			await Promise.resolve();
		} finally {
			hub.dispose();
		}
	});

	it("does not switch the live session when unassigning a project default with no global fallback", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		if (!projectModel) throw new Error("Expected bundled OpenAI model for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", projectSelector);

		const setModel = vi.fn(async () => ({ switched: true }));
		const showError = vi.fn();
		const roleCleared = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.includes("role cleared")) roleCleared.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel],
					getAvailable: () => [projectModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError,
		});
		try {
			hub.handleInput("\x1b[A"); // All models → Roles.
			hub.handleInput("\n"); // Enter the role rows (scope → list focus).
			hub.handleInput("\x7f"); // Backspace on DEFAULT to unassign.
			await roleCleared.promise;
			await Promise.resolve();

			expect(settings.getProjectModelRole("default")).toBeUndefined();
			expect(settings.getGlobalModelRole("default")).toBeUndefined();
			expect(setModel).not.toHaveBeenCalled();
			expect(showError).not.toHaveBeenCalled();
		} finally {
			hub.dispose();
		}
	});

	it("does not switch the live model when a --config overlay remains effective over the global default after the project default is unassigned", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		const overlayModel = getBundledModel("openai", "gpt-5.1");
		if (!projectModel || !globalModel || !overlayModel)
			throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const overlaySelector = `${overlayModel.provider}/${overlayModel.id}`;

		const testDir = path.join(os.tmpdir(), `selector-overlay-clear-${Snowflake.next()}`);
		const projectDir = path.join(testDir, "project");
		const overlayPath = path.join(testDir, "overlay.yml");
		fs.mkdirSync(projectDir, { recursive: true });
		fs.writeFileSync(overlayPath, `modelRoles:\n  default: ${overlaySelector}\n`);

		try {
			const settings = await Settings.loadIsolated({
				cwd: projectDir,
				agentDir: testDir,
				inMemory: true,
				configFiles: [overlayPath],
				overrides: { modelRoleStorage: "project" },
			});
			settings.setModelRole("default", globalSelector);
			settings.setProjectModelRole("default", projectSelector);

			// Sanity: the config overlay is authoritative over both the global and
			// project layers in the merged view.
			expect(settings.getGlobalModelRole("default")).toBe(globalSelector);
			expect(settings.getProjectModelRole("default")).toBe(projectSelector);
			expect(settings.getModelRole("default")).toBe(overlaySelector);

			const setModel = vi.fn(async () => ({ switched: true }));
			const statusInvalidate = vi.fn();
			const updateEditorBorderColor = vi.fn();
			const showError = vi.fn();
			const roleCleared = Promise.withResolvers<void>();
			const showStatus = vi.fn((message: string) => {
				if (message.includes("role cleared")) roleCleared.resolve();
			});
			const hub = openSelector({
				settings,
				session: {
					model: projectModel,
					modelRegistry: {
						getAll: () => [projectModel, globalModel, overlayModel],
						getAvailable: () => [projectModel, globalModel, overlayModel],
						getError: () => undefined,
						refresh: async () => {},
						refreshProvider: async () => {},
						getDiscoverableProviders: () => [],
						getProviderDiscoveryState: () => undefined,
						authStorage: { hasAuth: () => false },
					},
					scopedModels: [{ model: projectModel }, { model: globalModel }, { model: overlayModel }],
					getContextUsage: () => undefined,
					setModel,
					setThinkingLevel: vi.fn(),
				},
				statusLine: { refresh: statusInvalidate },
				updateEditorBorderColor,
				showStatus,
				showError,
			});
			try {
				hub.handleInput("\x1b[A"); // All models → Roles.
				hub.handleInput("\n"); // Enter the role rows (scope → list focus).
				hub.handleInput("\x7f"); // Backspace on DEFAULT to unassign.
				await roleCleared.promise;
				await Promise.resolve();

				expect(settings.getProjectModelRole("default")).toBeUndefined();
				expect(settings.getGlobalModelRole("default")).toBe(globalSelector);
				// The config overlay remains authoritative after the clear.
				expect(settings.getModelRole("default")).toBe(overlaySelector);
				// The overlay is effective (distinct from the hidden global default),
				// so the live model must NOT switch to either fallback — the overlay
				// stays authoritative and no session-side persistence is warranted.
				expect(setModel).not.toHaveBeenCalled();
				expect(showError).not.toHaveBeenCalled();
			} finally {
				hub.dispose();
			}
		} finally {
			if (fs.existsSync(testDir)) removeSyncWithRetries(testDir);
		}
	});

	it("does not switch the live model when a --config overlay byte-identical to the global default remains effective after the project default is unassigned", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const sharedModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !sharedModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const sharedSelector = `${sharedModel.provider}/${sharedModel.id}`;

		const testDir = path.join(os.tmpdir(), `selector-overlay-identical-${Snowflake.next()}`);
		const projectDir = path.join(testDir, "project");
		const overlayPath = path.join(testDir, "overlay.yml");
		fs.mkdirSync(projectDir, { recursive: true });
		fs.writeFileSync(overlayPath, `modelRoles:\n  default: ${sharedSelector}\n`);

		try {
			const settings = await Settings.loadIsolated({
				cwd: projectDir,
				agentDir: testDir,
				inMemory: true,
				configFiles: [overlayPath],
				overrides: { modelRoleStorage: "project" },
			});
			settings.setModelRole("default", sharedSelector);
			settings.setProjectModelRole("default", projectSelector);

			// Sanity: the config overlay and global layer carry the same raw value,
			// but the overlay is the effective source in the merged view.
			expect(settings.getGlobalModelRole("default")).toBe(sharedSelector);
			expect(settings.getProjectModelRole("default")).toBe(projectSelector);
			expect(settings.getModelRole("default")).toBe(sharedSelector);
			expect(settings.getModelRoleProvenance("default")).toBe("overlay");

			const setModel = vi.fn(async () => ({ switched: true }));
			const showError = vi.fn();
			const roleCleared = Promise.withResolvers<void>();
			const showStatus = vi.fn((message: string) => {
				if (message.includes("role cleared")) roleCleared.resolve();
			});
			const hub = openSelector({
				settings,
				session: {
					model: projectModel,
					modelRegistry: {
						getAll: () => [projectModel, sharedModel],
						getAvailable: () => [projectModel, sharedModel],
						getError: () => undefined,
						refresh: async () => {},
						refreshProvider: async () => {},
						getDiscoverableProviders: () => [],
						getProviderDiscoveryState: () => undefined,
						authStorage: { hasAuth: () => false },
					},
					scopedModels: [{ model: projectModel }, { model: sharedModel }],
					getContextUsage: () => undefined,
					setModel,
					setThinkingLevel: vi.fn(),
				},
				statusLine: { refresh: vi.fn() },
				updateEditorBorderColor: vi.fn(),
				showStatus,
				showError,
			});
			try {
				hub.handleInput("\x1b[A"); // All models → Roles.
				hub.handleInput("\n"); // Enter the role rows (scope → list focus).
				hub.handleInput("\x7f"); // Backspace on DEFAULT to unassign.
				await roleCleared.promise;
				await Promise.resolve();

				expect(settings.getProjectModelRole("default")).toBeUndefined();
				expect(settings.getGlobalModelRole("default")).toBe(sharedSelector);
				// The overlay is still effective with the same raw value as global.
				expect(settings.getModelRole("default")).toBe(sharedSelector);
				expect(settings.getModelRoleProvenance("default")).toBe("overlay");
				// Provenance is "overlay" (not "global"), so the live model must NOT
				// switch even though the raw values are byte-identical.
				expect(setModel).not.toHaveBeenCalled();
				expect(showError).not.toHaveBeenCalled();
			} finally {
				hub.dispose();
			}
		} finally {
			if (fs.existsSync(testDir)) removeSyncWithRetries(testDir);
		}
	});

	it("re-enables auto thinking from defaultThinkingLevel when the global default has no explicit thinking", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project", defaultThinkingLevel: AUTO_THINKING });
		settings.setProjectModelRole("default", projectSelector);
		settings.setModelRole("default", globalSelector);

		const setModel = vi.fn(async () => ({ switched: true }));
		const setThinkingLevel = vi.fn((level: unknown, persist?: boolean) => {
			if (level === AUTO_THINKING && persist) {
				cfgDefaultThinkingLevel.set(settings, AUTO_THINKING);
			}
		});
		const roleCleared = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.includes("role cleared")) roleCleared.resolve();
		});
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels: [{ model: projectModel }, { model: globalModel }],
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel,
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A");
			hub.handleInput("\n");
			hub.handleInput("\x7f");
			await roleCleared.promise;
			await Promise.resolve();

			expect(setModel).toHaveBeenCalledWith(
				globalModel,
				"default",
				expect.objectContaining({ persist: false, thinkingLevel: ThinkingLevel.Inherit }),
			);
			expect(setThinkingLevel).toHaveBeenCalledWith(AUTO_THINKING, true);
		} finally {
			hub.dispose();
		}
	});

	it("resolves the global fallback from scoped models when nonempty", async () => {
		const testTheme = await getThemeByName("dark");
		if (!testTheme) throw new Error("Failed to load dark theme for model selector test");
		setCurrentTheme(testTheme);

		const projectModel = getBundledModel("openai", "gpt-5.5");
		const globalModel = getBundledModel("openai", "gpt-5.6");
		if (!projectModel || !globalModel) throw new Error("Expected bundled OpenAI models for selector test");

		const projectSelector = `${projectModel.provider}/${projectModel.id}`;
		const globalSelector = `${globalModel.provider}/${globalModel.id}`;
		const settings = Settings.isolated({ modelRoleStorage: "project" });
		settings.setProjectModelRole("default", projectSelector);
		settings.setModelRole("default", globalSelector);

		const setModel = vi.fn(async () => ({ switched: true }));
		const roleCleared = Promise.withResolvers<void>();
		const showStatus = vi.fn((message: string) => {
			if (message.includes("role cleared")) roleCleared.resolve();
		});
		// scopedModels contains ONLY projectModel; the global model is NOT in scopedModels.
		const scopedModels = [{ model: projectModel }];
		const hub = openSelector({
			settings,
			session: {
				model: projectModel,
				modelRegistry: {
					getAll: () => [projectModel, globalModel],
					getAvailable: () => [projectModel, globalModel],
					getError: () => undefined,
					refresh: async () => {},
					refreshProvider: async () => {},
					getDiscoverableProviders: () => [],
					getProviderDiscoveryState: () => undefined,
					authStorage: { hasAuth: () => false },
				},
				scopedModels,
				getContextUsage: () => undefined,
				setModel,
				setThinkingLevel: vi.fn(),
			},
			statusLine: { refresh: vi.fn() },
			updateEditorBorderColor: vi.fn(),
			showStatus,
			showError: vi.fn(),
		});
		try {
			hub.handleInput("\x1b[A");
			hub.handleInput("\n");
			hub.handleInput("\x7f");
			await roleCleared.promise;
			await Promise.resolve();

			// Global model is not in scopedModels, so resolveModelRoleValue cannot
			// match it → setModel must NOT be called.
			expect(setModel).not.toHaveBeenCalled();
		} finally {
			hub.dispose();
		}
	});
});
