/** @jsxImportSource @oh-my-soup/pi-tui */
/**
 * The model hub's Daybreak (Trusted Access for Cyber) toggle: shown only when
 * the host reports the account eligible; alt+d (or the picker action) flips
 * it, and the status row, footer hint, picker action and per-model
 * `daybreak` badges follow the toggle state.
 */
import { afterEach, describe, expect, spyOn, test } from "bun:test";
import type { Model } from "@oh-my-soup/pi-ai";
import type { DaybreakAvailability } from "@oh-my-soup/pi-catalog/access-programs";
import { buildModel } from "@oh-my-soup/pi-catalog/build";
import type { UiNode } from "@oh-my-soup/pi-tui";
import { corpusEnvironment, describeTree } from "@oh-my-soup/pi-tui/testing/corpus";
import { createTestTerminal } from "@oh-my-soup/pi-tui/testing/terminal";
import { stripEscapes } from "@oh-my-soup/pi-tui/text/ansi";
import { logger } from "@oh-my-soup/pi-utils";
import type { TspPickerAction, TspPickerItem, TspText } from "@oh-my-soup/pi-wire";
import type { ModelHubRegistry, ModelHubSource } from "../../../../src/modes/view-model/overlays/model-hub";
import { ModelHub } from "../../../../src/ui/overlays/pickers/model-hub";
import type { ModelHubState } from "../../../../src/ui/overlays/pickers/model-hub-state";

const CYBER_SELECTOR = "openai-codex/gpt-cyber";
const PLAIN_SELECTOR = "openai-codex/gpt-plain";

function model(provider: string, id: string): Model {
	return buildModel({
		id,
		name: id,
		api: "ollama-chat",
		provider,
		baseUrl: "https://example.com",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 1024,
	});
}

const cyberModel = model("openai-codex", "gpt-cyber");
const plainModel = model("openai-codex", "gpt-plain");

interface Described {
	readonly k: string;
	readonly key?: string;
	readonly p?: Record<string, unknown>;
	readonly c?: readonly Described[];
}

interface Harness {
	readonly hub: ModelHubState;
	readonly source: ModelHubSource;
	/** The painted screen as plain text. */
	screen(): string;
	/** The picker's native description. */
	native(): Described;
	press(id: string): void;
	action(act: string, value?: string): void;
	toggles(): number;
	/** Settle the in-flight toggle (when the harness defers it). */
	release(): void;
	setAvailability(availability: DaybreakAvailability): void;
	setEnabled(enabled: boolean): void;
	setProgramModel(id: string | undefined): void;
}

const mounted: (() => void)[] = [];

afterEach(() => {
	for (const dispose of mounted.splice(0)) dispose();
});

function mount(
	availability: DaybreakAvailability | undefined,
	options: { deferred?: boolean; failNext?: "reject" | "throw"; models?: readonly Model[] } = {},
): Harness {
	let revision = 0;
	let enabled = false;
	let toggles = 0;
	let release = () => {};
	let failure = options.failNext;
	let programModel: string | undefined = cyberModel.id;
	const models = options.models ?? [cyberModel, plainModel];
	const daybreak: ModelHubSource["daybreak"] = availability && {
		get availability() {
			return availability ?? "unknown";
		},
		get enabled() {
			return enabled;
		},
		programFor: candidate => (candidate.id === programModel ? "daybreak_blue" : undefined),
		toggle: () => {
			toggles++;
			if (failure) {
				const mode = failure;
				failure = undefined;
				const error = new Error("Daybreak setting could not be saved");
				if (mode === "throw") throw error;
				return Promise.reject(error);
			}
			const flip = (): boolean => {
				enabled = !enabled;
				revision++;
				return enabled;
			};
			if (!options.deferred) return Promise.resolve(flip());
			const { promise, resolve } = Promise.withResolvers<boolean>();
			release = () => resolve(flip());
			return promise;
		},
	};
	const source: ModelHubSource = {
		get revision() {
			return revision;
		},
		disabledProviders: [],
		fallbackChains: {},
		modelRoleStorage: "global",
		cycleOrder: [],
		getProjectModelRole: () => undefined,
		getGlobalModelRole: () => CYBER_SELECTOR,
		getModelRoleSource: () => "default",
		defaultThinkingLevel: "high",
		modelProviderOrder: [],
		knownRoleIds: ["default"],
		mruOrder: [],
		modelPerf: new Map(),
		getModelRole: () => CYBER_SELECTOR,
		getRoleInfo: role => ({ name: role, section: "chat", accepts: () => true }),
		defaultRoleChain: () => [],
		resolveRoleValue: (value, candidates) => ({
			model: candidates.find(candidate => `${candidate.provider}/${candidate.id}` === value),
			explicitThinkingLevel: false,
		}),
		...(daybreak ? { daybreak } : {}),
	};
	const registry: ModelHubRegistry = {
		getError: () => undefined,
		getAvailable: () => [...models],
		getAll: () => [...models],
		authStorage: { keys: { source: () => undefined }, credentials: { list: () => [] } },
		getDiscoverableProviders: () => [],
		getProviderDiscoveryState: () => undefined,
		find: (provider, id) => models.find(entry => entry.provider === provider && entry.id === id),
		refreshIfStale: async () => false,
		refreshProvider: async () => {},
	};
	let hub: ModelHubState | undefined;
	const term = createTestTerminal(
		() => ({
			layer: (
				<ModelHub
					source={source}
					registry={registry}
					scopedModels={models.map(entry => ({ model: entry }))}
					callbacks={{ onAssign: () => true, onUnassign: () => {}, onCancel: () => {} }}
					terminalRows={() => 30}
					onState={state => {
						hub = state;
					}}
				/>
			),
		}),
		{ columns: 200, rows: 30 },
	);
	mounted.push(() => term.dispose());
	term.render();
	const find = (at: UiNode): UiNode | undefined =>
		at.kind === "picker"
			? at
			: at
					.children()
					.map(find)
					.find(found => found !== undefined);
	const picker = find(term.surface.layer()[0]!);
	if (!picker || !hub) throw new Error("the hub did not mount");
	term.focus(picker);
	const env = corpusEnvironment("dark");
	const state = hub;
	return {
		hub: state,
		source,
		screen: () => {
			term.render();
			return (term.fullscreen() ?? term.screen()).map(stripEscapes).join("\n");
		},
		native: () => describeTree(picker, env, 200) as Described,
		press: id => term.press(id),
		action: (act, value) => state.handleEvent({ type: "action", act, value }),
		toggles: () => toggles,
		release: () => release(),
		setAvailability: value => {
			availability = value;
		},
		setEnabled: value => {
			enabled = value;
		},
		setProgramModel: id => {
			programModel = id;
		},
	};
}

/** Lets a settled toggle's continuation run. */
const settle = (): Promise<void> => Bun.sleep(0);

/** The first painted line naming `id` (the model list's row). */
function rowOf(screen: string, id: string): string {
	return screen.split("\n").find(line => line.includes(id)) ?? "";
}

function textOf(value: unknown): string {
	if (typeof value === "string") return value;
	return Array.isArray(value) ? (value as Exclude<TspText, string>).map(part => part.t).join("") : "";
}

function daybreakAction(h: Harness): TspPickerAction | undefined {
	return (h.native().p?.actions as TspPickerAction[] | undefined)?.find(item => item.id === "daybreak");
}

/** The picker row for `id`, patched rows first. */
function pickerRow(h: Harness, id = CYBER_SELECTOR): TspPickerItem {
	const props = h.native().p ?? {};
	const added = props.itemsAdd as TspPickerItem[] | undefined;
	const items = props.items as TspPickerItem[] | undefined;
	const row = added?.find(item => item.id === id) ?? items?.find(item => item.id === id);
	if (!row || (props.itemsDel as string[] | undefined)?.includes(id)) throw new Error(`missing picker row ${id}`);
	return row;
}

function nodes(root: Described): Described[] {
	return [root, ...(root.c ?? []).flatMap(nodes)];
}

/** The `daybreak` badge of the preview pane, if any. */
function previewBadge(h: Harness): Record<string, unknown> | undefined {
	return nodes(h.native()).find(node => node.k === "badge" && node.p?.text === "daybreak")?.p;
}

describe("model hub Daybreak toggle", () => {
	test("alt+d flips the toggle; status, footer, badges and the picker action follow it", async () => {
		const h = mount("available");
		let screen = h.screen();
		expect(screen).toContain("Daybreak: off");
		expect(screen).toContain("daybreak off");
		expect(rowOf(screen, "gpt-cyber")).toContain("daybreak");
		expect(rowOf(screen, "gpt-plain")).not.toContain("daybreak");
		expect(daybreakAction(h)).toMatchObject({ label: "Daybreak: off", on: false });
		expect(textOf(h.native().p?.subtitle)).toContain("Daybreak: off");

		h.press("alt+d");
		await settle();
		expect(h.toggles()).toBe(1);
		screen = h.screen();
		expect(screen).toContain("Daybreak: on");
		expect(screen).toContain("daybreak on");
		expect(rowOf(screen, "gpt-cyber")).toContain("daybreak");
		expect(daybreakAction(h)).toMatchObject({ label: "Daybreak: on", on: true });

		h.press("alt+d");
		await settle();
		expect(h.toggles()).toBe(2);
		expect(h.screen()).toContain("Daybreak: off");
	});

	test("a pending toggle swallows repeated keys and actions, then re-enables the control", async () => {
		const h = mount("available", { deferred: true });
		h.press("alt+d");
		h.press("alt+d");
		h.action("daybreak");
		expect(h.toggles()).toBe(1);
		expect(daybreakAction(h)).toMatchObject({ on: false, disabled: "Saving Daybreak setting…" });
		expect(h.screen()).toContain("Daybreak: off");

		h.release();
		await settle();
		expect(h.screen()).toContain("Daybreak: on");
		expect(daybreakAction(h)?.disabled).toBeUndefined();

		h.action("daybreak");
		expect(h.toggles()).toBe(2);
		h.release();
		await settle();
		expect(h.screen()).toContain("Daybreak: off");
	});

	test("no Daybreak UI unless the account is eligible", () => {
		for (const availability of [undefined, "unknown", "unavailable"] as const) {
			const h = mount(availability);
			h.press("alt+d");
			h.action("daybreak");
			expect(h.toggles()).toBe(0);
			expect(h.screen().toLowerCase()).not.toContain("daybreak");
			expect(JSON.stringify(h.native()).toLowerCase()).not.toContain("daybreak");
		}
	});

	test("terminal rows follow live eligibility and toggle changes at the next interaction", () => {
		const h = mount("available");
		expect(rowOf(h.screen(), "gpt-cyber")).toContain("daybreak");
		h.setAvailability("unknown");
		h.action("noop");
		expect(h.screen().toLowerCase()).not.toContain("daybreak");
		h.setEnabled(true);
		h.setAvailability("available");
		h.action("noop");
		const screen = h.screen();
		expect(screen).toContain("Daybreak: on");
		expect(rowOf(screen, "gpt-cyber")).toContain("daybreak");
	});

	test("the next interaction brings native rows, controls and the preview up to live state", () => {
		const h = mount("unknown");
		expect(daybreakAction(h)).toBeUndefined();
		h.setAvailability("available");
		h.action("noop");
		expect(textOf(h.native().p?.subtitle)).toContain("Daybreak: off");
		expect(pickerRow(h).badges).toContainEqual({ text: "daybreak", tone: "muted" });

		h.hub.browser.selectSelector(CYBER_SELECTOR);
		expect(previewBadge(h)).toMatchObject({ text: "daybreak", tone: "muted" });
		h.setEnabled(true);
		h.action("noop");
		expect(pickerRow(h).badges).toContainEqual({ text: "daybreak", tone: "success" });
		expect(previewBadge(h)).toMatchObject({ text: "daybreak", tone: "success" });

		h.setAvailability("unavailable");
		h.action("noop");
		expect(JSON.stringify(h.native()).toLowerCase()).not.toContain("daybreak");
	});

	test("registry refreshes update per-model eligibility with the toggle unchanged", () => {
		const h = mount("available");
		expect(pickerRow(h).badges).toContainEqual({ text: "daybreak", tone: "muted" });
		h.setProgramModel(plainModel.id);
		h.hub.refreshAfterExternalMutation();
		expect(pickerRow(h).badges?.some(badge => badge.text === "daybreak")).toBe(false);
		expect(pickerRow(h, PLAIN_SELECTOR).badges).toContainEqual({ text: "daybreak", tone: "muted" });
		const screen = h.screen();
		expect(rowOf(screen, "gpt-cyber")).not.toContain("daybreak");
		expect(rowOf(screen, "gpt-plain")).toContain("daybreak");
	});

	test("a toggle patches only the rows whose badge changed", async () => {
		const models = [cyberModel, plainModel, ...Array.from({ length: 6 }, (_, i) => model("bulk", `m-${i}`))];
		const h = mount("available", { models });
		expect(pickerRow(h).badges).toContainEqual({ text: "daybreak", tone: "muted" });
		expect(daybreakAction(h)).toMatchObject({ label: "Daybreak: off", on: false });

		h.action("daybreak");
		await settle();
		expect((h.native().p?.itemsAdd as TspPickerItem[] | undefined)?.map(item => item.id)).toEqual([
			CYBER_SELECTOR,
		]);
		expect(pickerRow(h).badges).toContainEqual({ text: "daybreak", tone: "success" });
	});

	test("Daybreak stays within the picker row's three-badge limit on new beta models", () => {
		const h = mount("available", { models: [{ ...cyberModel, isNew: true, isBeta: true }, plainModel] });
		expect(pickerRow(h).badges).toHaveLength(3);
		expect(pickerRow(h).badges).toContainEqual({ text: "daybreak", tone: "muted" });
	});

	test("a printable d still searches; alt+d leaves the query untouched", async () => {
		const h = mount("available");
		h.press("d");
		expect(h.hub.browser.query).toBe("d");
		expect(h.toggles()).toBe(0);
		h.press("alt+d");
		await settle();
		expect(h.hub.browser.query).toBe("d");
		expect(h.toggles()).toBe(1);
	});

	test("Roles can toggle Daybreak, but an open strip and assignment cannot", async () => {
		const h = mount("available");
		h.action("assign");
		expect(h.hub.strip).not.toBeNull();
		h.press("alt+d");
		h.action("daybreak");
		expect(h.toggles()).toBe(0);
		expect(daybreakAction(h)).toBeUndefined();

		h.action("close");
		h.action("scope", "roles");
		h.press("alt+d");
		await settle();
		expect(h.toggles()).toBe(1);
		expect(textOf(h.native().p?.subtitle)).toContain("Daybreak: on");

		h.action("roles:pick");
		expect(h.hub.assigning).not.toBeNull();
		h.press("alt+d");
		h.action("daybreak");
		expect(h.toggles()).toBe(1);
		expect(daybreakAction(h)).toBeUndefined();
	});

	for (const failNext of ["reject", "throw"] as const) {
		test(`a ${failNext} failure is logged and releases the toggle for another attempt`, async () => {
			const warning = spyOn(logger, "warn").mockImplementation(() => {});
			try {
				const h = mount("available", { failNext });
				h.press("alt+d");
				await settle();
				expect(h.toggles()).toBe(1);
				expect(warning).toHaveBeenCalledWith("Model hub: Daybreak toggle failed", {
					error: "Error: Daybreak setting could not be saved",
				});
				expect(h.screen()).toContain("Daybreak: off");
				expect(daybreakAction(h)?.disabled).toBeUndefined();

				h.press("alt+d");
				await settle();
				expect(h.toggles()).toBe(2);
				expect(h.screen()).toContain("Daybreak: on");
			} finally {
				warning.mockRestore();
			}
		});
	}
});
