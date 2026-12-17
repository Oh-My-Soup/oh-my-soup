import { afterAll, describe, expect, it } from "bun:test";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { all } from "@oh-my-soup/pi-coding-agent/config/registry";
import { getSettingsForTab, SETTING_TABS, TAB_GROUPS } from "@oh-my-soup/pi-coding-agent/config/settings-defs";
import { createSettingsHost } from "@oh-my-soup/pi-coding-agent/config/settings-ui";
import { settingsScreen, setupSettingsWindow } from "../../helpers/settings-window";
import { cfgRetryUsageAwareFallback } from "@oh-my-soup/pi-coding-agent/session/settings";
import { cfgAdvisorEnabled } from "@oh-my-soup/pi-coding-agent/advisor/settings";
import { cfgSnapcompactShape } from "@oh-my-soup/pi-coding-agent/session/context-settings";
import { currentTheme, setCurrentTheme } from "@oh-my-soup/pi-tui/theme/runtime";

const restoreTheme = currentTheme();
afterAll(() => setCurrentTheme(restoreTheme));

describe("settings layout", () => {
	const mountSettingsWindow = setupSettingsWindow();

	it("every UI setting declares a group registered in TAB_GROUPS for its tab", () => {
		const violations: string[] = [];
		for (const setting of all()) {
			const ui = setting.ui;
			if (!ui) continue;
			if (!ui.group) {
				violations.push(`${setting.id}: missing ui.group`);
			} else if (!TAB_GROUPS[ui.tab].includes(ui.group)) {
				violations.push(`${setting.id}: group "${ui.group}" not in TAB_GROUPS["${ui.tab}"]`);
			}
		}
		expect(violations).toEqual([]);
	});

	it("exposes native terminal progress in appearance settings", () => {
		const def = getSettingsForTab(createSettingsHost().entries, "appearance").find(
			def => def.path === "terminal.showProgress",
		);

		expect(def).toMatchObject({
			type: "boolean",
			label: "Native Terminal Progress",
			group: "Display",
		});
	});

	it("exposes every accepted snapcompact shape in the settings submenu", () => {
		const def = getSettingsForTab(createSettingsHost().entries, "context").find(
			def => def.path === "snapcompact.shape",
		);

		expect(def?.type).toBe("submenu");
		if (def?.type !== "submenu") throw new Error("snapcompact.shape should render as a submenu");
		const values = def.options.map(option => option.value);
		// Upstream renamed the embedded-font `silver16-bw` shape to `cjk16-bw`.
		expect(values).toContain("cjk16-bw");
		expect(values).toEqual([...(cfgSnapcompactShape.enumValues ?? [])]);
	});

	it("shows provider request limits as a providers services submenu setting", () => {
		const [def] = getSettingsForTab(createSettingsHost().entries, "providers").filter(
			item => item.path === "providers.maxInFlightRequests",
		);

		expect(def).toMatchObject({
			path: "providers.maxInFlightRequests",
			type: "providerLimits",
			tab: "providers",
			group: "Services",
		});
	});

	it("exposes retry fallback chains as editable JSON in the model settings", () => {
		const def = getSettingsForTab(createSettingsHost().entries, "model").find(
			item => item.path === "retry.fallbackChains",
		);

		expect(def).toMatchObject({
			path: "retry.fallbackChains",
			type: "text",
			tab: "model",
			group: "Retry & Fallback",
			label: "Retry Fallback Chains",
		});
		if (!def) throw new Error("retry.fallbackChains setting definition missing");

		const description = def.description.toLowerCase();
		expect(description).toContain("json");
		expect(description).toContain("fallback");
		expect(description).toContain("selector");
	});

	it("getSettingsForTab returns contiguous groups in TAB_GROUPS order", () => {
		for (const tab of SETTING_TABS) {
			const defs = getSettingsForTab(createSettingsHost().entries, tab);
			expect(defs.length).toBeGreaterThan(0);

			// Collapse the def sequence into the order groups first appear.
			const sequence: string[] = [];
			for (const def of defs) {
				const group = def.group ?? "";
				if (sequence[sequence.length - 1] !== group) sequence.push(group);
			}

			// Contiguous: no group appears twice in the collapsed sequence.
			expect(new Set(sequence).size).toBe(sequence.length);

			// Ordered: grouped sections follow the TAB_GROUPS declaration order.
			const grouped = sequence.filter(group => group !== "");
			const expected = TAB_GROUPS[tab].filter(group => grouped.includes(group));
			expect(grouped).toEqual(expected);
		}
	});

	it.each([
		["advisor dependents behind advisor.enabled", ["advisor.syncBacklog", "advisor.immuneTurns"], cfgAdvisorEnabled],
		// Usage-aware fallback is an opt-in advanced policy: its tuning shows once it is on.
		[
			"usage reserve tuning behind retry.usageAwareFallback",
			["retry.usageReservePct", "retry.usageReservePolicy"],
			cfgRetryUsageAwareFallback,
		],
	] as const)("gates %s", (_, paths, gate) => {
		const defs = getSettingsForTab(createSettingsHost().entries, "model").filter(def =>
			paths.includes(def.path as never),
		);
		expect(defs.map(def => def.path)).toEqual([...paths]);
		for (const def of defs) expect(def.condition?.()).toBe(false);
		gate.set(Settings.instance, true);
		for (const def of defs) expect(def.condition?.()).toBe(true);
	});

	it("offers every composer shape in the composer.shape menu", () => {
		const term = mountSettingsWindow();
		term.type("composer shape");
		// Open the composer.shape menu
		term.press("enter");
		const rendered = settingsScreen(term);
		expect(rendered).toContain("Composer Shape");
		expect(rendered).toContain("Rounded Box");
		expect(rendered).toContain("Claude Code");
	});
});
