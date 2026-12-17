import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { buildModel } from "@oh-my-soup/pi-catalog/build";
import {
	collapseBuiltVariants,
	collapseVariants,
	deriveThinkingPairFamilies,
	getVariantAliasSources,
	isCollapsedVariantSpec,
	resolveBareVariantSelector,
	resolveVariantSelector,
	reviewedCollapseTable,
	type VariantCollapseTable,
} from "@oh-my-soup/pi-catalog/compat/collapse";
import { stripThinkingVariantSuffix } from "@oh-my-soup/pi-catalog/compat/taxonomy";
import {
	ANTIGRAVITY_PRIMARY_ENDPOINT,
	fetchAntigravityDiscoveryModels,
} from "@oh-my-soup/pi-catalog/discovery/antigravity";
import { Effort } from "@oh-my-soup/pi-catalog/effort";
import { resolveProviderModels } from "@oh-my-soup/pi-catalog/model-manager";
import {
	defaultSupportedEffort,
	mapEffortToGoogleThinkingLevel,
	resolveWireModelId,
} from "@oh-my-soup/pi-catalog/model-thinking";
import { getBundledModel, getBundledModels } from "@oh-my-soup/pi-catalog/models";
import { googleAntigravityModelManagerOptions } from "@oh-my-soup/pi-catalog/provider-models/google";
import type { Api, ModelSpec } from "@oh-my-soup/pi-catalog/types";

function requireReviewedTable(provider: string): VariantCollapseTable {
	const table = reviewedCollapseTable(provider);
	if (table === undefined) throw new Error(`missing reviewed collapse table for ${provider}`);
	return table;
}

const antigravityTable = requireReviewedTable("google-antigravity");
const cursorTable = requireReviewedTable("cursor");
const devinTable = requireReviewedTable("devin");
const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

function specBuilder<TApi extends Api>(
	api: TApi,
	provider: string,
	baseUrl: string,
	defaults: Partial<ModelSpec<TApi>>,
) {
	return (id: string, overrides: Partial<ModelSpec<TApi>> = {}): ModelSpec<TApi> => ({
		id,
		name: id,
		api,
		provider,
		baseUrl,
		reasoning: false,
		input: ["text"],
		cost: ZERO_COST,
		contextWindow: 200_000,
		maxTokens: 64_000,
		...defaults,
		...overrides,
	});
}

const pairSpec = specBuilder("openai-completions", "venice", "https://api.venice.ai/api/v1", {
	cost: { input: 1, output: 2, cacheRead: 0.1, cacheWrite: 0 },
});
const memberSpec = specBuilder("google-gemini-cli", "google-antigravity", "https://daily-cloudcode-pa.googleapis.com", {
	reasoning: true,
	input: ["text", "image"],
	contextWindow: 1_048_576,
	maxTokens: 65_535,
});
const cursorMemberSpec = specBuilder("cursor-agent", "cursor", "https://api2.cursor.sh", {});
const devinMemberSpec = specBuilder("devin-agent", "devin", "https://server.codeium.com", {
	reasoning: true,
	supportsTools: true,
});

const PAIR_THINKING = { mode: "budget", efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High] } as const;
const thinkingTwin = (id: string, overrides: Partial<ModelSpec<"openai-completions">> = {}) =>
	pairSpec(id, { reasoning: true, thinking: PAIR_THINKING, ...overrides });

function byId<T extends { id: string }>(items: readonly T[], id: string): T {
	const found = items.find(item => item.id === id);
	if (!found) throw new Error(`${id} did not collapse`);
	return found;
}

const ids = (items: readonly { id: string }[]) => items.map(item => item.id).sort();
const collapseDevin = (rawIds: readonly string[]) =>
	collapseVariants(
		rawIds.map(id => devinMemberSpec(id)),
		{ table: devinTable },
	);
const wire = (spec: ModelSpec, effort: Effort | undefined) => resolveWireModelId(buildModel(spec), effort);

const FLASH_TRIPLET = () => [
	memberSpec("gemini-3.5-flash-extra-low", { maxTokens: 32_000 }),
	memberSpec("gemini-3.5-flash-low"),
	memberSpec("gemini-3-flash-agent", { input: ["text"] }),
];

describe("collapseVariants with a reviewed table", () => {
	it("collapses the 3.5-flash triplet into one routed logical spec", () => {
		const out = collapseVariants([...FLASH_TRIPLET(), memberSpec("gemini-2.5-flash-lite")], {
			table: antigravityTable,
		});

		expect(out.map(m => m.id).sort()).toEqual(["gemini-2.5-flash-lite", "gemini-3.5-flash"]);
		// Non-family specs pass through by reference.
		expect(out.find(m => m.id === "gemini-2.5-flash-lite")?.thinking).toBeUndefined();
		const flash = out.find(m => m.id === "gemini-3.5-flash");
		expect(flash?.name).toBe("Gemini 3.5 Flash");
		expect(flash?.requestModelId).toBe("gemini-3.5-flash-extra-low");
		// Capability union: max caps, image support from any member.
		expect(flash?.maxTokens).toBe(65_535);
		expect(flash?.input).toEqual(["text", "image"]);
		expect(flash?.thinking?.mode).toBe("budget");
		expect(flash?.thinking?.efforts).toEqual([Effort.Minimal, Effort.Low, Effort.Medium, Effort.High]);
		expect(flash?.thinking?.effortBudgets).toEqual({
			minimal: 1000,
			low: 1000,
			medium: 4000,
			high: 10000,
		});
		expect(flash?.thinking?.suppressWhenOff).toBe(true);
		expect(flash?.thinking?.effortRouting).toEqual({
			off: "gemini-3.5-flash-extra-low",
			minimal: "gemini-3.5-flash-extra-low",
			low: "gemini-3.5-flash-extra-low",
			medium: "gemini-3.5-flash-low",
			high: "gemini-3-flash-agent",
		});
	});

	it("collapses Gemini 3.6 Flash tiers into one routed logical spec", () => {
		const out = collapseVariants(
			[
				memberSpec("gemini-3.6-flash-high"),
				memberSpec("gemini-3.6-flash-low"),
				memberSpec("gemini-3.6-flash-medium"),
				memberSpec("gemini-3.6-flash-tiered"),
			],
			{ table: antigravityTable },
		);

		expect(out).toHaveLength(1);
		const flash = out[0];
		expect(flash?.id).toBe("gemini-3.6-flash");
		expect(flash?.name).toBe("Gemini 3.6 Flash");
		expect(flash?.requestModelId).toBe("gemini-3.6-flash-low");
		expect(flash?.thinking).toEqual({
			mode: "google-level",
			efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High],
			requiresEffort: true,
			effortRouting: {
				minimal: "gemini-3.6-flash-low",
				low: "gemini-3.6-flash-low",
				medium: "gemini-3.6-flash-medium",
				high: "gemini-3.6-flash-high",
			},
		});

		const model = buildModel(flash as ModelSpec<"google-gemini-cli">);
		expect(resolveWireModelId(model, Effort.Minimal)).toBe("gemini-3.6-flash-low");
		expect(resolveWireModelId(model, Effort.Low)).toBe("gemini-3.6-flash-low");
		expect(resolveWireModelId(model, Effort.Medium)).toBe("gemini-3.6-flash-medium");
		expect(resolveWireModelId(model, Effort.High)).toBe("gemini-3.6-flash-high");
	});

	it("folds the gemini-3.7-flash-tiered alias into gemini-3.7-flash so :minimal sends LOW not MINIMAL (#10016)", () => {
		const out = collapseVariants(
			[
				memberSpec("gemini-3.7-flash-high"),
				memberSpec("gemini-3.7-flash-low"),
				memberSpec("gemini-3.7-flash-medium"),
				memberSpec("gemini-3.7-flash-tiered"),
			],
			{ table: antigravityTable },
		);

		expect(out).toHaveLength(1);
		const flash = out[0];
		expect(flash?.id).toBe("gemini-3.7-flash");
		expect(flash?.thinking?.effortRouting).toEqual({
			minimal: "gemini-3.7-flash-low",
			low: "gemini-3.7-flash-low",
			medium: "gemini-3.7-flash-medium",
			high: "gemini-3.7-flash-high",
		});

		// The actual regression: Cloud Code Assist rejects thinkingLevel MINIMAL on
		// this SKU with HTTP 400, so the collapsed routing must downgrade both :off
		// (floored to minimal by requiresEffort) and :minimal to LOW on the wire.
		const model = buildModel(flash as ModelSpec<"google-gemini-cli">);
		expect(mapEffortToGoogleThinkingLevel(Effort.Minimal, model)).toBe("LOW");
		expect(mapEffortToGoogleThinkingLevel(Effort.Low, model)).toBe("LOW");
		expect(resolveWireModelId(model, Effort.Minimal)).toBe("gemini-3.7-flash-low");
	});

	it("dedupes a stale standalone gemini-3.7-flash-tiered snapshot into the collapsed gemini-3.7-flash (#10016)", () => {
		// Mirrors the bundled catalog snapshot: the already-collapsed logical id
		// plus a raw -tiered alias that older snapshots emitted as its own
		// MINIMAL-sending model. Runtime collapse must fold the alias away.
		const collapsedFlash = memberSpec("gemini-3.7-flash", {
			requestModelId: "gemini-3.7-flash-low",
			thinking: {
				mode: "google-level",
				efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High],
				requiresEffort: true,
				effortRouting: {
					minimal: "gemini-3.7-flash-low",
					low: "gemini-3.7-flash-low",
					medium: "gemini-3.7-flash-medium",
					high: "gemini-3.7-flash-high",
				},
			},
		});
		const staleTiered = memberSpec("gemini-3.7-flash-tiered", {
			thinking: {
				mode: "google-level",
				efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High],
				requiresEffort: true,
			},
		});

		const out = collapseVariants([collapsedFlash, staleTiered], { table: antigravityTable });
		expect(out.map(m => m.id)).toEqual(["gemini-3.7-flash"]);
		expect(out[0]?.thinking?.effortRouting?.minimal).toBe("gemini-3.7-flash-low");
	});

	it("bundles only the routed gemini-3.7-flash model after generation (#10016)", () => {
		const models = getBundledModels("google-antigravity");
		expect(models.some(model => model.id === "gemini-3.7-flash-tiered")).toBe(false);

		const flash = getBundledModel("google-antigravity", "gemini-3.7-flash");
		expect(flash?.thinking?.effortRouting?.minimal).toBe("gemini-3.7-flash-low");
		expect(flash ? mapEffortToGoogleThinkingLevel(Effort.Minimal, flash) : undefined).toBe("LOW");
	});

	it("instantiates the gemini-{rev}-flash template for a generation no reviewed entry names", () => {
		// Discovery advertises a brand-new Flash revision: the template must
		// collapse it like 3.6/3.7 without a per-revision KDL entry, while a
		// pre-3.6 sibling set (outside `revision=">=3.6"`) stays expanded and the
		// concrete 3.5 family keeps precedence over the template.
		const out = collapseVariants(
			[
				memberSpec("gemini-3.9-flash-high"),
				memberSpec("gemini-3.9-flash-low"),
				memberSpec("gemini-3.9-flash-medium"),
				memberSpec("gemini-3.9-flash-tiered"),
				memberSpec("gemini-2.9-flash-low"),
				memberSpec("gemini-2.9-flash-high"),
				memberSpec("gemini-3.5-flash-low"),
			],
			{ table: antigravityTable },
		);

		expect(out.map(m => m.id)).toEqual([
			"gemini-3.9-flash",
			"gemini-2.9-flash-low",
			"gemini-2.9-flash-high",
			"gemini-3.5-flash",
		]);
		const flash = out[0];
		expect(flash?.name).toBe("Gemini 3.9 Flash");
		expect(flash?.requestModelId).toBe("gemini-3.9-flash-low");
		expect(flash?.thinking?.effortRouting).toEqual({
			minimal: "gemini-3.9-flash-low",
			low: "gemini-3.9-flash-low",
			medium: "gemini-3.9-flash-medium",
			high: "gemini-3.9-flash-high",
		});
		expect(out[3]?.thinking?.effortRouting).toEqual({ medium: "gemini-3.5-flash-low" });

		const model = buildModel(flash as ModelSpec<"google-gemini-cli">);
		expect(model.thinking?.mode).toBe("google-level");
		expect(resolveWireModelId(model, Effort.Minimal)).toBe("gemini-3.9-flash-low");
		expect(resolveVariantSelector("google-antigravity", "gemini-3.9-flash-tiered")).toBe("gemini-3.9-flash");
		expect(resolveVariantSelector("google-antigravity", "gemini-2.9-flash-low")).toBeUndefined();
	});

	it("drops routes whose target member is absent", () => {
		const out = collapseVariants([memberSpec("gemini-3.5-flash-extra-low")], { table: antigravityTable });

		expect(out).toHaveLength(1);
		expect(out[0]?.id).toBe("gemini-3.5-flash");
		expect(out[0]?.requestModelId).toBe("gemini-3.5-flash-extra-low");
		// minimal+low route to extra-low (present); medium (flash-low) and high
		// (flash-agent) targets are absent and drop.
		expect(out[0]?.thinking?.effortRouting).toEqual({
			off: "gemini-3.5-flash-extra-low",
			minimal: "gemini-3.5-flash-extra-low",
			low: "gemini-3.5-flash-extra-low",
		});
	});

	it("routes both bare and -thinking sonnet 4.6 ids to the bare wire id (backend has no -thinking twin)", () => {
		const out = collapseVariants(
			[
				memberSpec("claude-sonnet-4-6", { maxTokens: 64_000 }),
				memberSpec("claude-sonnet-4-6-thinking", { maxTokens: 64_000 }),
			],
			{ table: antigravityTable },
		);

		expect(out).toHaveLength(1);
		const spec = out[0];
		expect(spec?.id).toBe("claude-sonnet-4-6");
		// Default wire id equals the logical id — requestModelId is omitted and
		// no effortRouting is needed; the request-body `thinkingBudget` carries
		// per-effort behavior on a single shared wire id.
		expect(spec?.requestModelId).toBeUndefined();
		expect(spec?.thinking?.effortRouting).toBeUndefined();
		expect(spec?.thinking?.mode).toBe("budget");

		const model = buildModel(spec as ModelSpec<"google-gemini-cli">);
		expect(resolveWireModelId(model, undefined)).toBe("claude-sonnet-4-6");
		expect(resolveWireModelId(model, Effort.High)).toBe("claude-sonnet-4-6");
	});

	it("collapses a bare-only sonnet 4.6 discovery to the bare wire id", () => {
		const out = collapseVariants([memberSpec("claude-sonnet-4-6", { maxTokens: 64_000 })], {
			table: antigravityTable,
		});

		expect(out).toHaveLength(1);
		const spec = out[0];
		expect(spec?.id).toBe("claude-sonnet-4-6");
		expect(spec?.requestModelId).toBeUndefined();
		expect(spec?.thinking?.effortRouting).toBeUndefined();

		const model = buildModel(spec as ModelSpec<"google-gemini-cli">);
		// Regression: previously this routed thinking efforts to a non-existent
		// `claude-sonnet-4-6-thinking` wire id and 404'd on the backend.
		expect(resolveWireModelId(model, Effort.High)).toBe("claude-sonnet-4-6");
		expect(resolveWireModelId(model, undefined)).toBe("claude-sonnet-4-6");
	});

	it("routes every opus 4.6 request to the -thinking wire id (the only one the backend exposes)", () => {
		const out = collapseVariants([memberSpec("claude-opus-4-6-thinking")], { table: antigravityTable });

		expect(out).toHaveLength(1);
		const spec = out[0];
		expect(spec?.id).toBe("claude-opus-4-6");
		expect(spec?.requestModelId).toBe("claude-opus-4-6-thinking");
		expect(spec?.thinking?.effortRouting).toBeUndefined();

		const model = buildModel(spec as ModelSpec<"google-gemini-cli">);
		// Thinking-off and every effort fall back through requestModelId to
		// the only wire id the backend actually serves.
		expect(resolveWireModelId(model, undefined)).toBe("claude-opus-4-6-thinking");
		expect(resolveWireModelId(model, Effort.High)).toBe("claude-opus-4-6-thinking");
	});

	it("reconciles a stale Sonnet 4.6 snapshot whose routing still targets the dead -thinking wire id", () => {
		// Bundled `models.json` and SQLite cache rows written before #3071
		// route every effort to `claude-sonnet-4-6-thinking` (a wire id
		// `daily-cloudcode-pa` does not expose). The `retiredMembers` entry
		// triggers `reconcileRetiredRouting`, which re-points every retired
		// route to the live bare wire id.
		const stale: ModelSpec<"google-gemini-cli"> = {
			...memberSpec("claude-sonnet-4-6", { maxTokens: 64_000 }),
			requestModelId: "claude-sonnet-4-6",
			thinking: {
				mode: "budget",
				efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High],
				effortRouting: {
					off: "claude-sonnet-4-6",
					[Effort.Minimal]: "claude-sonnet-4-6-thinking",
					[Effort.Low]: "claude-sonnet-4-6-thinking",
					[Effort.Medium]: "claude-sonnet-4-6-thinking",
					[Effort.High]: "claude-sonnet-4-6-thinking",
				},
			},
		};
		const out = collapseVariants([stale], { table: antigravityTable });

		expect(out).toHaveLength(1);
		const spec = out[0];
		expect(spec?.id).toBe("claude-sonnet-4-6");
		expect(spec?.thinking?.effortRouting).toEqual({
			off: "claude-sonnet-4-6",
			minimal: "claude-sonnet-4-6",
			low: "claude-sonnet-4-6",
			medium: "claude-sonnet-4-6",
			high: "claude-sonnet-4-6",
		});

		const model = buildModel(spec as ModelSpec<"google-gemini-cli">);
		expect(resolveWireModelId(model, Effort.High)).toBe("claude-sonnet-4-6");
	});

	it("reconciles a stale Opus 4.6 snapshot whose routing still targets the dead bare wire id", () => {
		// Defensive: a stale snapshot with `off`/efforts pointing at the bare
		// `claude-opus-4-6` (never exposed by Antigravity) is re-pointed to
		// the live `-thinking` wire id by `reconcileRetiredRouting`.
		const stale: ModelSpec<"google-gemini-cli"> = {
			...memberSpec("claude-opus-4-6"),
			requestModelId: "claude-opus-4-6",
			thinking: {
				mode: "budget",
				efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High],
				effortRouting: {
					off: "claude-opus-4-6",
					[Effort.Minimal]: "claude-opus-4-6",
					[Effort.Low]: "claude-opus-4-6",
					[Effort.Medium]: "claude-opus-4-6",
					[Effort.High]: "claude-opus-4-6",
				},
			},
		};
		const out = collapseVariants([stale], { table: antigravityTable });

		expect(out).toHaveLength(1);
		const spec = out[0];
		expect(spec?.id).toBe("claude-opus-4-6");
		expect(spec?.requestModelId).toBe("claude-opus-4-6-thinking");
		expect(spec?.thinking?.effortRouting).toEqual({
			off: "claude-opus-4-6-thinking",
			minimal: "claude-opus-4-6-thinking",
			low: "claude-opus-4-6-thinking",
			medium: "claude-opus-4-6-thinking",
			high: "claude-opus-4-6-thinking",
		});

		const model = buildModel(spec as ModelSpec<"google-gemini-cli">);
		expect(resolveWireModelId(model, undefined)).toBe("claude-opus-4-6-thinking");
		expect(resolveWireModelId(model, Effort.High)).toBe("claude-opus-4-6-thinking");
	});

	it("renames single-member families through requestModelId with no routing", () => {
		const out = collapseVariants([memberSpec("gpt-oss-120b-medium", { input: ["text"] })], {
			table: antigravityTable,
		});

		expect(out[0]?.id).toBe("gpt-oss-120b");
		expect(out[0]?.requestModelId).toBe("gpt-oss-120b-medium");
		expect(out[0]?.thinking?.effortRouting).toBeUndefined();
		expect(out[0]?.thinking?.mode).toBe("budget");
	});

	it("is idempotent and dedupes mixed raw+collapsed input", () => {
		const once = collapseVariants(FLASH_TRIPLET(), { table: antigravityTable });
		expect(collapseVariants(once, { table: antigravityTable })).toEqual(once);

		// Stale raw members beside the live collapsed entry dedupe away; the
		// collapsed entry wins verbatim.
		const mixed = [...once, memberSpec("gemini-3.5-flash-low"), memberSpec("gemini-3-flash-agent")];
		const deduped = collapseVariants(mixed, { table: antigravityTable });
		expect(deduped).toEqual(once);
	});

	it("keeps every routed member's Antigravity wire profile on the collapsed row", () => {
		const profiled = (id: string, modelEnum: string) =>
			memberSpec(id, { antigravityWireProfiles: { [id]: { modelEnum, thinkingBudget: 1000 } } });
		const fresh = collapseVariants(
			[profiled("gemini-3.5-flash-extra-low", "M1"), profiled("gemini-3.5-flash-low", "M2")],
			{ table: antigravityTable },
		);
		expect(fresh[0]?.antigravityWireProfiles).toEqual({
			"gemini-3.5-flash-extra-low": { modelEnum: "M1", thinkingBudget: 1000 },
			"gemini-3.5-flash-low": { modelEnum: "M2", thinkingBudget: 1000 },
		});

		// A collapsed snapshot that predates profiles takes the live members' own.
		const snapshot = collapseVariants(FLASH_TRIPLET(), { table: antigravityTable });
		const merged = collapseVariants([...snapshot, profiled("gemini-3-flash-agent", "M3")], {
			table: antigravityTable,
		});
		expect(merged).toHaveLength(1);
		expect(merged[0]?.antigravityWireProfiles).toEqual({
			"gemini-3-flash-agent": { modelEnum: "M3", thinkingBudget: 1000 },
		});
	});

	it("collapses the 3.1-pro family on the budget transport with the +1 budgets", () => {
		const out = collapseVariants([memberSpec("gemini-3.1-pro-low"), memberSpec("gemini-pro-agent")], {
			table: antigravityTable,
		});
		const pro = out.find(m => m.id === "gemini-3.1-pro");
		expect(pro?.thinking?.mode).toBe("budget");
		expect(pro?.thinking?.effortBudgets).toEqual({ low: 1001, high: 10001 });
		expect(pro?.thinking?.effortRouting).toEqual({
			off: "gemini-3.1-pro-low",
			low: "gemini-3.1-pro-low",
			high: "gemini-pro-agent",
		});
	});

	it("refreshes a stale alias-keyed flash snapshot in place to the budget contract", () => {
		// Bundled snapshots key the flash family under the recycled `gemini-3-flash`
		// id on the old level transport. That exact id is load-bearing, so it is
		// refreshed in place (same id) rather than re-keyed to `gemini-3.5-flash`.
		const stale: ModelSpec<"google-gemini-cli"> = {
			...memberSpec("gemini-3-flash"),
			reasoning: true,
			thinking: { mode: "google-level", efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High] },
		};
		const out = collapseVariants([stale], { table: antigravityTable });
		const flash = out.find(m => m.id === "gemini-3-flash");
		expect(flash).toBeDefined();
		expect(flash?.thinking?.mode).toBe("budget");
		expect(flash?.thinking?.effortBudgets).toEqual({ minimal: 1000, low: 1000, medium: 4000, high: 10000 });
		expect(flash?.thinking?.effortRouting?.high).toBe("gemini-3-flash-agent");
		expect(flash?.requestModelId).toBe("gemini-3.5-flash-extra-low");
	});

	it("heals a stale alias row alongside the canonical row (merge coexistence)", () => {
		// The model-manager merge keeps both the bundled exact `gemini-3-flash`
		// and the discovered canonical `gemini-3.5-flash` (exact-id merge); both
		// must land on the budget transport and neither is dropped.
		const stale: ModelSpec<"google-gemini-cli"> = {
			...memberSpec("gemini-3-flash"),
			reasoning: true,
			thinking: { mode: "google-level", efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High] },
		};
		const canonical = collapseVariants(FLASH_TRIPLET(), { table: antigravityTable }).find(
			m => m.id === "gemini-3.5-flash",
		);
		expect(canonical).toBeDefined();
		const out = collapseVariants([stale, canonical as ModelSpec<"google-gemini-cli">], { table: antigravityTable });
		expect(out.map(m => m.id).sort()).toEqual(["gemini-3-flash", "gemini-3.5-flash"]);
		expect(out.find(m => m.id === "gemini-3-flash")?.thinking?.mode).toBe("budget");
		expect(out.find(m => m.id === "gemini-3.5-flash")?.thinking?.mode).toBe("budget");
	});

	it("refreshes a stale family.id-keyed 3.1-pro snapshot in place to the budget contract", () => {
		// Pass-through branch: a bundled collapsed `gemini-3.1-pro` on the old level
		// transport with no live members refreshes from the hand table.
		const stale: ModelSpec<"google-gemini-cli"> = {
			...memberSpec("gemini-3.1-pro"),
			reasoning: true,
			requestModelId: "gemini-3.1-pro-low",
			thinking: {
				mode: "google-level",
				efforts: [Effort.Low, Effort.High],
				effortRouting: { off: "gemini-3.1-pro-low", low: "gemini-3.1-pro-low", high: "gemini-pro-agent" },
				suppressWhenOff: true,
			},
		};
		const out = collapseVariants([stale], { table: antigravityTable });
		const pro = out.find(m => m.id === "gemini-3.1-pro");
		expect(pro?.thinking?.mode).toBe("budget");
		expect(pro?.thinking?.effortBudgets).toEqual({ low: 1001, high: 10001 });
	});
});

describe("stripThinkingVariantSuffix", () => {
	it.each([
		["kimi-k2-thinking", "kimi-k2"],
		["hf:moonshotai/Kimi-K2-Thinking", "hf:moonshotai/Kimi-K2"],
		["xiaomi/mimo-v2-flash-thinking-original", "xiaomi/mimo-v2-flash-original"],
		["[Kiro] claude-opus-4-8-thinking [X]", "[Kiro] claude-opus-4-8 [X]"],
		// Infix `reasoning` pairs live siblings and dated `-thinking-2507` forms keep pairing.
		["perplexity/sonar-reasoning-pro", "perplexity/sonar-pro"],
		["qwen3-235b-a22b-thinking-2507", "qwen3-235b-a22b-2507"],
		["kimi-k2", undefined],
		// OpenRouter route variants use `:thinking` — a different mechanism.
		["anthropic/claude-3.7-sonnet:thinking", undefined],
		["thinkingcap-1", undefined],
		// `non-thinking` names the NON-thinking SKU.
		["deepseek-non-thinking-v3.2-exp", undefined],
	])("%s -> %s", (id, expected) => {
		expect(stripThinkingVariantSuffix(id)).toBe(expected);
	});
});

describe("deriveThinkingPairFamilies", () => {
	it("derives a pair family routing off to bare and efforts to -thinking", () => {
		const specs = [pairSpec("kimi-k2"), thinkingTwin("kimi-k2-thinking")];
		const families = deriveThinkingPairFamilies(specs);
		expect(families).toHaveLength(1);
		expect(families[0]?.id).toBe("kimi-k2");
		expect(families[0]?.members).toEqual(["kimi-k2", "kimi-k2-thinking"]);
		expect(families[0]?.routing).toEqual({
			off: "kimi-k2",
			minimal: "kimi-k2-thinking",
			low: "kimi-k2-thinking",
			medium: "kimi-k2-thinking",
			high: "kimi-k2-thinking",
		});

		const out = collapseVariants(specs, { table: { families } });
		expect(out).toHaveLength(1);
		expect(out[0]?.id).toBe("kimi-k2");
		expect(out[0]?.requestModelId).toBeUndefined();
		expect(out[0]?.reasoning).toBe(true);
		expect(out[0]?.thinking?.effortRouting?.[Effort.High]).toBe("kimi-k2-thinking");
		expect(out[0]?.thinking?.effortRouting?.off).toBe("kimi-k2");
	});

	it("collapses metadata-poor twins using the bare member's surface", () => {
		// Aggregators routinely ship the twin with reasoning:false, no
		// thinking config, and zero (unknown) pricing — name wins.
		const base = pairSpec("xiaomi/mimo-v2-flash", {
			reasoning: true,
			cost: { input: 0.09, output: 0.29, cacheRead: 0.045, cacheWrite: 0 },
			thinking: { mode: "effort", efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High, Effort.XHigh] },
		});
		const twin = pairSpec("xiaomi/mimo-v2-flash-thinking", { cost: ZERO_COST });
		const families = deriveThinkingPairFamilies([base, twin]);
		expect(families).toHaveLength(1);
		expect(families[0]?.thinking?.mode).toBe("effort");

		const out = collapseVariants([base, twin], { table: { families } });
		expect(out).toHaveLength(1);
		expect(out[0]?.reasoning).toBe(true);
		expect(out[0]?.cost.input).toBe(0.09);
		expect(out[0]?.thinking?.effortRouting?.[Effort.XHigh]).toBe("xiaomi/mimo-v2-flash-thinking");
		expect(out[0]?.thinking?.effortRouting?.off).toBe("xiaomi/mimo-v2-flash");
	});

	it("collapses zero-cost metadata-less twins with a derived surface", () => {
		const base = pairSpec("TEE/kimi-k2.5", { cost: ZERO_COST });
		const twin = pairSpec("TEE/kimi-k2.5-thinking", { cost: ZERO_COST });
		const families = deriveThinkingPairFamilies([base, twin]);
		expect(families).toHaveLength(1);
		expect(families[0]?.thinking?.efforts.length).toBeGreaterThan(0);

		const out = collapseVariants([base, twin], { table: { families } });
		expect(out.map(m => m.id)).toEqual(["TEE/kimi-k2.5"]);
		// Effort routing to a live thinking id forces reasoning even though upstream marked neither member.
		expect(out[0]?.reasoning).toBe(true);
		expect(out[0]?.thinking?.effortRouting?.off).toBe("TEE/kimi-k2.5");
	});

	it.each([
		[
			"price-divergent twins",
			[
				pairSpec("kimi-k2"),
				thinkingTwin("kimi-k2-thinking", { cost: { input: 3, output: 6, cacheRead: 0.1, cacheWrite: 0 } }),
			],
		],
		["orphan thinking ids", [thinkingTwin("moonshot.kimi-k2-thinking")]],
		[
			"api-mismatched twins",
			[
				pairSpec("kimi-k2"),
				{
					...thinkingTwin("kimi-k2-thinking"),
					api: "anthropic-messages",
				} as unknown as ModelSpec<"openai-completions">,
			],
		],
	])("never merges %s", (_label, specs) => {
		expect(deriveThinkingPairFamilies(specs)).toEqual([]);
	});

	it("defers to hand-table families for claimed ids", () => {
		const specs = [
			memberSpec("claude-sonnet-4-6"),
			memberSpec("claude-sonnet-4-6-thinking", { thinking: PAIR_THINKING }),
		];
		expect(deriveThinkingPairFamilies(specs, antigravityTable)).toEqual([]);
	});

	it("applies hand tables and derived pairs per provider", () => {
		const out = collapseVariants([
			memberSpec("gemini-3.5-flash-extra-low"),
			devinMemberSpec("claude-opus-5-low"),
			pairSpec("kimi-k2"),
			thinkingTwin("kimi-k2-thinking"),
			// Same ids on a provider without a table or a live bare twin stay.
			thinkingTwin("qwen3-vl-32b-thinking", { provider: "aimlapi" }),
		]);
		expect(out.map(m => `${m.provider}/${m.id}`).sort()).toEqual([
			"aimlapi/qwen3-vl-32b-thinking",
			"devin/claude-opus-5",
			"google-antigravity/gemini-3.5-flash",
			"venice/kimi-k2",
		]);
	});
});

describe("Devin tier routing", () => {
	const family = (id: string) => byId(devinTable.families, id);

	it("compiles mandatory effort only for families without an off route", () => {
		expect(family("claude-opus-4-8").thinking?.requiresEffort).toBe(true);
		const nemotron = family("nemotron-3-ultra");
		expect(nemotron.routing.off).toBe("nemotron-3-ultra-none");
		expect(nemotron.thinking?.requiresEffort).toBeUndefined();
	});

	it("collapses entitled variants and resolves the selected effort to the wire UID", () => {
		const collapsed = collapseDevin([
			"claude-5-fable-low",
			"claude-5-fable-medium",
			"claude-5-fable-high",
			"claude-5-fable-xhigh",
			"claude-5-fable-max",
			"swe-1-7-medium",
			"swe-1-7",
			"gemini-3-7-flash-minimal",
			"gemini-3-7-flash-low",
			"gemini-3-7-flash-medium",
			"gemini-3-7-flash-high",
		]);
		expect(ids(collapsed)).toEqual(["claude-fable-5", "gemini-3-7-flash", "swe-1-7"]);
		expect(wire(byId(collapsed, "claude-fable-5"), Effort.XHigh)).toBe("claude-5-fable-xhigh");
		expect(wire(byId(collapsed, "swe-1-7"), Effort.Medium)).toBe("swe-1-7-medium");
		expect(wire(byId(collapsed, "swe-1-7"), Effort.Max)).toBe("swe-1-7");

		const gemini = byId(collapsed, "gemini-3-7-flash");
		expect(gemini.requestModelId).toBe("gemini-3-7-flash-medium");
		const geminiModel = buildModel(gemini);
		expect(geminiModel.thinking?.defaultLevel).toBe(Effort.Medium);
		expect(resolveWireModelId(geminiModel, Effort.High)).toBe("gemini-3-7-flash-high");
		// No `off` route: thinking-off falls back to the default wire uid.
		expect(resolveWireModelId(geminiModel, undefined)).toBe("gemini-3-7-flash-medium");
	});

	it("renames the single-uid Haiku config without inventing an effort surface", () => {
		expect(family("claude-haiku-4-5").members).toEqual(["MODEL_PRIVATE_11"]);
		const [spec] = collapseDevin(["MODEL_PRIVATE_11"]);
		expect(spec?.id).toBe("claude-haiku-4-5");
		expect(spec?.requestModelId).toBe("MODEL_PRIVATE_11");
		// One uid means no controllable surface, but the model still reasons.
		expect(spec?.reasoning).toBe(true);
		expect(spec?.thinking).toBeUndefined();
		expect(spec && buildModel(spec).thinking).toBeUndefined();
	});

	it("collapses the 1M GLM-5.2 variants into one entry with proper effort routing", () => {
		const paid = collapseVariants(
			[
				devinMemberSpec("glm-5-2-1m", { contextWindow: 1_000_000 }),
				devinMemberSpec("glm-5-2-max-1m", { contextWindow: 1_000_000 }),
				devinMemberSpec("glm-5-2-none-1m", { contextWindow: 1_000_000, reasoning: false }),
			],
			{ table: devinTable },
		);
		expect(paid).toHaveLength(1);
		expect(paid[0]?.id).toBe("glm-5-2-1m");
		expect(paid[0]?.contextWindow).toBe(1_000_000);
		expect(paid[0]?.thinking?.effortRouting).toEqual({
			off: "glm-5-2-none-1m",
			high: "glm-5-2-1m",
			xhigh: "glm-5-2-max-1m",
		});
	});
});

describe("Cursor Grok tier routing (issue #8803)", () => {
	const RAW_SIBLINGS = [
		...["low", "medium", "high"].map(tier => `cursor-grok-4.5-${tier}`),
		...["low", "medium", "high", "xhigh"].map(tier => `cursor-grok-4.6-${tier}`),
	].flatMap(id => [id, `${id}-fast`]);

	it("collapses effort siblings per -fast lane, routes efforts, and defaults to -medium (issue #9478)", () => {
		const collapsed = collapseVariants(
			RAW_SIBLINGS.map(id => cursorMemberSpec(id)),
			{ table: cursorTable },
		);
		expect(ids(collapsed)).toEqual(["4.5", "4.5-fast", "4.6", "4.6-fast"].map(s => `cursor-grok-${s}`));

		const g46 = byId(collapsed, "cursor-grok-4.6");
		expect(g46.name).toBe("Grok 4.6");
		// Effort route forces reasoning even though every member said false.
		expect(g46.reasoning).toBe(true);
		expect(g46.thinking?.mode).toBe("effort");
		expect(g46.thinking?.efforts).toEqual([Effort.Low, Effort.Medium, Effort.High, Effort.XHigh]);
		expect(g46.thinking?.requiresEffort).toBe(true);
		expect(wire(g46, Effort.XHigh)).toBe("cursor-grok-4.6-xhigh");
		expect(wire(byId(collapsed, "cursor-grok-4.6-fast"), Effort.High)).toBe("cursor-grok-4.6-high-fast");
		// 4.5 has no xhigh sibling: the ceiling stays at high.
		expect(byId(collapsed, "cursor-grok-4.5").thinking?.efforts).toEqual([Effort.Low, Effort.Medium, Effort.High]);

		// The Start plan refuses the -low floor; the collapsed default and
		// effort-less clamp target must both be the fixed-settings tier.
		for (const spec of collapsed) {
			const requestModelId = spec.id.replace(/(-fast)?$/, "-medium$1");
			expect(spec.requestModelId).toBe(requestModelId);
			const model = buildModel(spec);
			expect(defaultSupportedEffort(model)).toBe(Effort.Medium);
			expect(resolveWireModelId(model, defaultSupportedEffort(model))).toBe(requestModelId);
		}
	});

	it("collapses built Grok 4.7 rows per service-tier lane before their per-row effort ladders leak (#12773)", () => {
		const tiers = ["low", "medium", "high", "xhigh"];
		const collapsed = collapseBuiltVariants(
			[...tiers.map(tier => `grok-4.7-${tier}`), ...tiers.map(tier => `grok-4.7-${tier}-fast`)].map(id =>
				buildModel({ ...cursorMemberSpec(id), reasoning: true }),
			),
		);
		expect(collapsed.map(model => model.id)).toEqual(["grok-4.7", "grok-4.7-fast"]);
		const [grok, fast] = collapsed;
		if (!grok || !fast) throw new Error("grok-4.7 lanes did not collapse");
		expect(grok.thinking?.efforts).toEqual([Effort.Low, Effort.Medium, Effort.High, Effort.XHigh]);
		expect(fast.thinking?.efforts).toEqual([Effort.Low, Effort.Medium, Effort.High, Effort.XHigh]);
		expect(resolveWireModelId(grok, Effort.XHigh)).toBe("grok-4.7-xhigh");
		expect(resolveWireModelId(fast, Effort.XHigh)).toBe("grok-4.7-xhigh-fast");
		expect(resolveWireModelId(fast, Effort.Low)).toBe("grok-4.7-low-fast");
	});

	it("re-points a stale collapsed snapshot pinned to -low back to -medium (issue #9478)", () => {
		const stale: ModelSpec<"cursor-agent"> = {
			...cursorMemberSpec("cursor-grok-4.6"),
			name: "Grok 4.6",
			reasoning: true,
			requestModelId: "cursor-grok-4.6-low",
			thinking: {
				mode: "effort",
				efforts: [Effort.Low, Effort.Medium, Effort.High, Effort.XHigh],
				requiresEffort: true,
				effortRouting: Object.fromEntries(
					(["low", "medium", "high", "xhigh"] as const).map(tier => [tier, `cursor-grok-4.6-${tier}`]),
				),
			},
		};
		const requestIdAfter = (extra: string[], snapshot = stale) =>
			byId(
				collapseBuiltVariants([buildModel(snapshot), ...extra.map(id => buildModel(cursorMemberSpec(id)))]),
				"cursor-grok-4.6",
			).requestModelId;
		// Offline pass-through (no live siblings) and online discovery both re-point.
		expect(requestIdAfter([])).toBe("cursor-grok-4.6-medium");
		expect(
			requestIdAfter(RAW_SIBLINGS.filter(id => id.startsWith("cursor-grok-4.6-") && !id.endsWith("-fast"))),
		).toBe("cursor-grok-4.6-medium");
		// Account-specific discovery can omit the preferred tier. Do not route
		// effort-less requests to a sibling the account did not advertise.
		expect(
			requestIdAfter(["cursor-grok-4.6-low", "cursor-grok-4.6-high"], {
				...stale,
				requestModelId: "cursor-grok-4.6-medium",
			}),
		).toBe("cursor-grok-4.6-low");
	});
});

describe("Cursor GPT-5.6 tier routing (issue #9025)", () => {
	const TIERS = ["none", "low", "medium", "high", "xhigh", "max"];
	const RAW_SIBLINGS = ["luna", "sol", "terra"].flatMap(variant =>
		TIERS.flatMap(tier => [`gpt-5.6-${variant}-${tier}`, `gpt-5.6-${variant}-${tier}-fast`]),
	);
	const bundledLuna = (overrides: Partial<ModelSpec<"cursor-agent">> = {}): ModelSpec<"cursor-agent"> => ({
		...cursorMemberSpec("gpt-5.6-luna"),
		name: "GPT-5.6 Luna",
		cursorMaxMode: false,
		requestModelId: "gpt-5.6-luna-none",
		thinking: {
			mode: "effort",
			efforts: [Effort.Low, Effort.Medium, Effort.High, Effort.XHigh, Effort.Max],
			effortRouting: {
				off: "gpt-5.6-luna-none",
				...Object.fromEntries(TIERS.slice(1).map(tier => [tier, `gpt-5.6-luna-${tier}`])),
			},
		},
		...overrides,
	});

	it("collapses the 36 siblings into six lanes, keeping max mode when only the premium tiers carry it", () => {
		// The collapsed row is what the cursor-agent transport reads for the
		// `max_mode` request flag, while the wire id comes from effort routing —
		// dropping the flag sends `max_mode: false` on a max-mode-only wire id.
		const maxModeTier = /-(xhigh|max)(-fast)?$/;
		const collapsed = collapseVariants(
			RAW_SIBLINGS.map(id => cursorMemberSpec(id, { cursorMaxMode: maxModeTier.test(id) })),
			{ table: cursorTable },
		);
		expect(ids(collapsed)).toEqual(["luna", "sol", "terra"].flatMap(v => [`gpt-5.6-${v}`, `gpt-5.6-${v}-fast`]));
		const luna = byId(collapsed, "gpt-5.6-luna");
		expect(luna.thinking?.efforts).toEqual([Effort.Low, Effort.Medium, Effort.High, Effort.XHigh, Effort.Max]);
		// `-none` is the thinking-off tier; the -fast lane routes onto its own sibling ids.
		expect(wire(byId(collapsed, "gpt-5.6-sol"), undefined)).toBe("gpt-5.6-sol-none");
		expect(wire(byId(collapsed, "gpt-5.6-terra-fast"), Effort.XHigh)).toBe("gpt-5.6-terra-xhigh-fast");
		expect(luna.cursorMaxMode).toBe(true);
		expect(wire(luna, Effort.Max)).toBe("gpt-5.6-luna-max");
		// The OR cannot say which tier needed max mode, so the transport reads the members' own markers per wire id.
		expect(luna.cursorMaxModeRoutes).toEqual(
			Object.fromEntries(TIERS.map(tier => [`gpt-5.6-luna-${tier}`, tier === "xhigh" || tier === "max"])),
		);
	});

	it("lifts the live max-mode flag onto a bundled collapsed row (existing-collapsed merge)", () => {
		// The existing-collapsed pass-through keeps the snapshot verbatim, so live
		// `-xhigh`/`-max` marks have to be lifted onto the row.
		const bundled = buildModel(bundledLuna({ reasoning: true }));
		const tiers = (marked: boolean) =>
			TIERS.map(tier =>
				buildModel(
					cursorMemberSpec(`gpt-5.6-luna-${tier}`, {
						cursorMaxMode: marked && (tier === "xhigh" || tier === "max"),
					}),
				),
			);
		const luna = byId(collapseBuiltVariants([bundled, ...tiers(true)]), "gpt-5.6-luna");
		expect(luna.cursorMaxMode).toBe(true);
		expect(resolveWireModelId(luna, Effort.Max)).toBe("gpt-5.6-luna-max");
		expect(luna.cursorMaxModeRoutes?.["gpt-5.6-luna-max"]).toBe(true);
		expect(luna.cursorMaxModeRoutes?.["gpt-5.6-luna-low"]).toBe(false);
		// A roster that marks no tier leaves the snapshot's own flag alone.
		expect(byId(collapseBuiltVariants([bundled, ...tiers(false)]), "gpt-5.6-luna").cursorMaxMode).toBe(false);
	});

	it("derives max mode from bundled routing when Cursor discovery is unavailable", () => {
		const [luna] = collapseVariants([bundledLuna()], { table: cursorTable });
		expect(luna?.cursorMaxMode).toBe(true);
	});
});

describe("Cursor generic tier routing (issue #9237)", () => {
	it("collapses live pure-effort siblings into logical standard and fast lanes", () => {
		const raw = ["none", "minimal", "low", "medium", "high", "xhigh", "max"].flatMap(tier => [
			cursorMemberSpec(`gpt-5.5-${tier}`, { name: `GPT-5.5 ${tier}` }),
			cursorMemberSpec(`gpt-5.5-${tier}-fast`, { name: `GPT-5.5 ${tier} Fast` }),
		]);
		const collapsed = collapseVariants(raw);
		expect(ids(collapsed)).toEqual(["gpt-5.5", "gpt-5.5-fast"]);
		const standard = byId(collapsed, "gpt-5.5");
		const fast = byId(collapsed, "gpt-5.5-fast");
		expect(standard.name).toBe("GPT-5.5");
		expect(fast.name).toBe("GPT-5.5 Fast");
		expect(standard.thinking?.efforts).toEqual([
			Effort.Minimal,
			Effort.Low,
			Effort.Medium,
			Effort.High,
			Effort.XHigh,
			Effort.Max,
		]);
		expect(wire(standard, undefined)).toBe("gpt-5.5-none");
		expect(wire(standard, Effort.XHigh)).toBe("gpt-5.5-xhigh");
		expect(wire(fast, Effort.Max)).toBe("gpt-5.5-max-fast");
	});

	it("maps Cursor's extra-high suffix to xhigh", () => {
		const collapsed = collapseVariants(
			["none", "low", "extra-high"].map(tier => cursorMemberSpec(`gpt-5.5-${tier}`, { name: `GPT-5.5 ${tier}` })),
		);
		expect(collapsed.map(model => model.id)).toEqual(["gpt-5.5"]);
		expect(collapsed[0]?.thinking?.efforts).toEqual([Effort.Low, Effort.XHigh]);
		expect(collapsed[0] && wire(collapsed[0], Effort.XHigh)).toBe("gpt-5.5-extra-high");
	});

	it("keeps a reference-backed base and its existing thinking ladders intact", () => {
		const ladder = { mode: "effort", efforts: [Effort.Low, Effort.Medium, Effort.High, Effort.XHigh] } as const;
		const raw = [
			cursorMemberSpec("gpt-5.2", { reasoning: true, contextWindow: 400_000, thinking: ladder }),
			cursorMemberSpec("gpt-5.2-low", { contextWindow: 400_000 }),
			cursorMemberSpec("gpt-5.2-high", { reasoning: true, contextWindow: 400_000, thinking: ladder }),
		];
		const collapsed = collapseVariants(raw);
		expect(collapsed.map(model => model.id)).toEqual(raw.map(model => model.id));
		expect(collapsed[0]?.thinking?.efforts).toEqual(ladder.efforts);
		expect(collapsed[0]?.contextWindow).toBe(400_000);
	});

	it.each([
		[
			"context SKUs differ",
			[
				cursorMemberSpec("gemini-3.6-flash-low", { contextWindow: 200_000 }),
				cursorMemberSpec("gemini-3.6-flash-high", { contextWindow: 1_000_000 }),
			],
		],
		[
			"max-mode SKUs differ",
			[
				cursorMemberSpec("gemini-3.7-flash-low", { cursorMaxMode: false }),
				cursorMemberSpec("gemini-3.7-flash-max", { cursorMaxMode: true }),
			],
		],
		[
			"names are product -max or split -thinking",
			[
				"gpt-5.1-codex-low",
				"gpt-5.1-codex-max",
				"gpt-5.1-codex-max-high",
				"gpt-5.1-codex-max-xhigh",
				"claude-opus-5-low",
				"claude-opus-5-medium",
				"claude-opus-5-high",
				"claude-opus-5-thinking-xhigh",
				"claude-opus-5-thinking-max",
			].map(id => cursorMemberSpec(id)),
		],
	])("keeps tier-looking siblings separate when %s", (_label, raw) => {
		expect(collapseVariants(raw).map(model => model.id)).toEqual(raw.map(model => model.id));
	});

	it("dedupes live tiers beside matching collapsed static rows", () => {
		const raw = ["low", "high"].flatMap(tier => [
			buildModel(cursorMemberSpec(`review-merged-9237-${tier}`)),
			buildModel(cursorMemberSpec(`review-merged-9237-${tier}-fast`)),
		]);
		const merged = collapseBuiltVariants([...collapseBuiltVariants(raw), ...raw]);
		expect(ids(merged)).toEqual(["review-merged-9237", "review-merged-9237-fast"]);
		expect(resolveWireModelId(byId(merged, "review-merged-9237"), Effort.High)).toBe("review-merged-9237-high");
	});

	it("retargets internal model references whose destination tier collapses", () => {
		const sourceOverrides = {
			contextPromotionTarget: "cursor/review-promotion-target-low",
			compactionModel: "review-promotion-target-high",
		};
		const collapsed = collapseVariants([
			cursorMemberSpec("review-promotion-target-low"),
			cursorMemberSpec("review-promotion-target-high"),
			cursorMemberSpec("review-promotion-source-none", sourceOverrides),
			cursorMemberSpec("review-promotion-source-high", sourceOverrides),
		]);
		const source = byId(collapsed, "review-promotion-source");
		expect(source.contextPromotionTarget).toBe("cursor/review-promotion-target");
		expect(source.compactionModel).toBe("review-promotion-target");
	});

	it("preserves references to live tiers after an earlier family becomes unsafe", () => {
		collapseVariants([
			cursorMemberSpec("review-changing-target-low"),
			cursorMemberSpec("review-changing-target-high"),
		]);
		const collapsed = collapseVariants([
			cursorMemberSpec("review-changing-target-low", { contextWindow: 200_000 }),
			cursorMemberSpec("review-changing-target-high", { contextWindow: 1_000_000 }),
			cursorMemberSpec("review-changing-source", {
				contextPromotionTarget: "cursor/review-changing-target-low",
				compactionModel: "review-changing-target-high",
			}),
		]);
		const source = byId(collapsed, "review-changing-source");
		expect(source.contextPromotionTarget).toBe("cursor/review-changing-target-low");
		expect(source.compactionModel).toBe("review-changing-target-high");
	});
});

describe("variant aliases", () => {
	it("resolves members per provider, in bare lookups, and in reverse", () => {
		expect(resolveVariantSelector("devin", "claude-opus-5-xhigh")).toBe("claude-opus-5");
		expect(resolveVariantSelector("devin", "claude-opus-5-max-fast")).toBe("claude-opus-5-fast");
		expect(resolveVariantSelector("anthropic", "claude-opus-5-low")).toBeUndefined();

		const hit = resolveBareVariantSelector("CLAUDE-OPUS-5-LOW");
		expect(hit?.id).toBe("claude-opus-5");
		expect(hit?.providers).toContain("devin");
		expect(resolveBareVariantSelector("gpt-4o")).toBeUndefined();

		const sources = getVariantAliasSources("devin", "claude-opus-5");
		expect(sources).toContain("claude-opus-5-low");
		expect(sources).toContain("claude-opus-5-max");
		expect(getVariantAliasSources("openai", "gpt-4o")).toEqual([]);
	});

	it("resolves Antigravity members and recycled ids", () => {
		expect(resolveVariantSelector("google-antigravity", "gemini-3.5-flash-low")).toBe("gemini-3.5-flash");
		expect(resolveVariantSelector("google-antigravity", "gemini-3.7-flash-tiered")).toBe("gemini-3.7-flash");
		expect(resolveVariantSelector("google-antigravity", "gemini-3-flash")).toBe("gemini-3.5-flash");
		expect(resolveVariantSelector("google-antigravity", "gemini-2.5-flash-thinking")).toBe("gemini-2.5-flash");
		expect(resolveVariantSelector("google-antigravity", "gemini-2.5-flash-lite")).toBeUndefined();
		expect(resolveVariantSelector("anthropic", "claude-sonnet-4-6-thinking")).toBeUndefined();

		const hit = resolveBareVariantSelector("GEMINI-3.5-FLASH-LOW");
		expect(hit?.id).toBe("gemini-3.5-flash");
		expect(hit?.providers).toContain("google-antigravity");

		const sources = getVariantAliasSources("google-antigravity", "gemini-3.5-flash");
		expect(sources).toContain("gemini-3.5-flash-extra-low");
		expect(sources).toContain("gemini-3.5-flash-low");
		expect(sources).toContain("gemini-3-flash");
	});

	it("registers selector aliases for dynamically collapsed Cursor tier families", () => {
		const collapsed = collapseVariants(
			["low", "high", "low-fast", "high-fast"].map(tier => cursorMemberSpec(`review-model-9237-${tier}`)),
		);
		expect(ids(collapsed)).toEqual(["review-model-9237", "review-model-9237-fast"]);
		expect(resolveVariantSelector("cursor", "review-model-9237-high")).toBe("review-model-9237");
		expect(resolveVariantSelector("CURSOR", "review-model-9237-low-fast")).toBe("review-model-9237-fast");
		expect(resolveBareVariantSelector("review-model-9237-high")).toEqual({
			id: "review-model-9237",
			providers: ["cursor"],
		});
		expect(getVariantAliasSources("cursor", "review-model-9237")).toEqual([
			"review-model-9237-low",
			"review-model-9237-high",
		]);
		expect(getVariantAliasSources("cursor", "review-model-9237-fast")).toEqual([
			"review-model-9237-low-fast",
			"review-model-9237-high-fast",
		]);
	});

	it("keeps provider-scoped aliases out of bare-id and reverse lookups", () => {
		const aliases = {
			opus: "claude-opus-5",
			haiku: "claude-haiku-4-5",
			gpt: "gpt-5-6-terra",
			swe: "swe-1-7-lightning",
		};
		expect(resolveVariantSelector("devin", "SWE")).toBe("swe-1-7-lightning");
		for (const alias in aliases) {
			expect(resolveVariantSelector("devin", alias)).toBe(aliases[alias as keyof typeof aliases]);
			// Generic labels must stay meaningless without a provider.
			expect(resolveBareVariantSelector(alias)).toBeUndefined();
			expect(resolveVariantSelector("cursor", alias)).toBeUndefined();
			expect(resolveVariantSelector("google-antigravity", alias)).toBeUndefined();
		}
		// ...and must never re-key config off the collapsed model.
		expect(getVariantAliasSources("devin", "claude-opus-5")).not.toContain("opus");
	});

	it.each([
		["gpt-5.6-terra", "gpt-5-6-terra"],
		["swe-1.7-lightning", "swe-1-7-lightning"],
		["claude-haiku-4.5", "claude-haiku-4-5"],
		// Members still win over provider aliases.
		["claude-opus-5-max", "claude-opus-5"],
	])("resolves the native Devin spelling %s to %s", (selector, logical) => {
		expect(resolveVariantSelector("devin", selector)).toBe(logical);
	});

	it("scopes collapsed-spec detection to routing and hand-table families", () => {
		const [collapsed] = collapseDevin(["claude-opus-5-low"]);
		expect(collapsed && isCollapsedVariantSpec(collapsed)).toBe(true);
		expect(isCollapsedVariantSpec(devinMemberSpec("claude-opus-5-low"))).toBe(false);
		// Copilot long-context variants carry requestModelId but are NOT
		// collapsed specs — the generator rebake must not skip them.
		expect(
			isCollapsedVariantSpec(
				pairSpec("claude-opus-4.7-1m", { provider: "github-copilot", requestModelId: "claude-opus-4.7" }),
			),
		).toBe(false);
	});
});

describe("resolveWireModelId", () => {
	it("survives buildModel and routes per effort with requestModelId fallback", () => {
		const [collapsed] = collapseDevin(["low", "medium", "high", "xhigh", "max"].map(tier => `claude-opus-5-${tier}`));
		if (!collapsed) throw new Error("claude-opus-5 did not collapse");
		const model = buildModel(collapsed);
		expect(model.thinking?.effortRouting).toEqual(collapsed.thinking?.effortRouting);
		expect(resolveWireModelId(model, Effort.High)).toBe("claude-opus-5-high");
		expect(resolveWireModelId(model, Effort.Max)).toBe("claude-opus-5-max");

		// Dropped route (partial family) falls back to requestModelId.
		const [partial] = collapseDevin(["claude-opus-5-low"]);
		expect(partial && wire(partial, Effort.High)).toBe("claude-opus-5-low");
		// Models without routing serialize their own id.
		expect(wire(pairSpec("kimi-k2"), Effort.High)).toBe("kimi-k2");
	});
});

describe("merge-point collapsing (resolveProviderModels)", () => {
	async function tempDb(): Promise<string> {
		const dir = await fs.mkdtemp(path.join(os.tmpdir(), "variant-collapse-"));
		return path.join(dir, "models.db");
	}

	it("converges stale static raw ids with collapsed dynamic results", async () => {
		const cacheDbPath = await tempDb();
		const staticModels = ["claude-opus-5-low", "claude-opus-5-high", "standalone-model"].map(id =>
			devinMemberSpec(id),
		);
		const liveCollapsed = collapseDevin(["claude-opus-5-low", "claude-opus-5-high"]);
		const resolve = (dynamic: ModelSpec[] | null) =>
			resolveProviderModels(
				{ providerId: "devin", staticModels, fetchDynamicModels: () => Promise.resolve(dynamic), cacheDbPath },
				"online",
			);

		expect(ids((await resolve(liveCollapsed)).models)).toEqual(["claude-opus-5", "standalone-model"]);
		// The cache snapshot written above is collapsed too: a later resolve
		// whose dynamic fetch fails must not resurrect raw ids.
		const offline = await resolve(null);
		expect(offline.models.filter(m => m.id.startsWith("claude-opus-5")).map(m => m.id)).toEqual(["claude-opus-5"]);
	});

	it("collapses X/X-thinking pairs for providers without a hand table", async () => {
		const result = await resolveProviderModels(
			{
				providerId: "venice",
				staticModels: [pairSpec("kimi-k2"), thinkingTwin("kimi-k2-thinking")],
				cacheDbPath: await tempDb(),
			},
			"offline",
		);
		expect(result.models.map(m => m.id)).toEqual(["kimi-k2"]);
		const model = result.models[0];
		expect(model?.reasoning).toBe(true);
		expect(model && resolveWireModelId(model, Effort.High)).toBe("kimi-k2-thinking");
		expect(model && resolveWireModelId(model, undefined)).toBe("kimi-k2");
	});
});

describe("antigravity discovery collapsing", () => {
	const payload = {
		models: {
			"gemini-3.5-flash-extra-low": {
				displayName: "Gemini 3.5 Flash (Extra Low)",
				supportsThinking: true,
				supportsImages: true,
				maxTokens: 1_048_576,
				maxOutputTokens: 65_536,
			},
			"gemini-3.5-flash-low": {
				displayName: "Gemini 3.5 Flash (Low)",
				supportsThinking: true,
				supportsImages: true,
				maxTokens: 1_048_576,
				maxOutputTokens: 65_536,
			},
			"gemini-3-flash-agent": {
				displayName: "Gemini 3 Flash Agent",
				supportsThinking: true,
				supportsImages: true,
				thinkingBudget: 10_000,
			},
			"gemini-3.7-flash-low": {
				displayName: "Gemini 3.7 Flash Low",
				supportsThinking: true,
				supportsImages: true,
				maxTokens: 1_048_576,
				maxOutputTokens: 65_536,
			},
			"gemini-3.7-flash-medium": {
				displayName: "Gemini 3.7 Flash Medium",
				supportsThinking: true,
				supportsImages: true,
				maxTokens: 1_048_576,
				maxOutputTokens: 65_536,
			},
			"gemini-3.7-flash-high": {
				displayName: "Gemini 3.7 Flash High",
				supportsThinking: true,
				supportsImages: true,
				maxTokens: 1_048_576,
				maxOutputTokens: 65_536,
			},
			"claude-sonnet-4-6": { displayName: "Claude Sonnet 4.6", supportsThinking: true, supportsImages: true },
			"claude-sonnet-4-6-thinking": {
				displayName: "Claude Sonnet 4.6 Thinking",
				supportsThinking: true,
				supportsImages: true,
			},
			"gemini-2.5-flash": { displayName: "Gemini 2.5 Flash", supportsThinking: true, supportsImages: true },
			"gemini-2.5-flash-thinking": { displayName: "Gemini 2.5 Flash Thinking", supportsThinking: true },
			chat_20706: { displayName: "Chat Internal" },
			"internal-model": { displayName: "Internal", isInternal: true },
		},
	};
	const fetcher = Object.assign(
		(_input: Parameters<typeof fetch>[0], _init?: Parameters<typeof fetch>[1]) =>
			Promise.resolve(new Response(JSON.stringify(payload), { status: 200 })),
		{ preconnect: fetch.preconnect },
	);

	it("returns collapsed logical entries and keeps the denylist", async () => {
		const models = (await fetchAntigravityDiscoveryModels({ token: "t", endpoint: "https://cca.test", fetcher }))
			?.models;

		expect(models?.map(m => m.id).sort()).toEqual([
			"claude-sonnet-4-6",
			"gemini-2.5-flash",
			"gemini-3.5-flash",
			"gemini-3.7-flash",
		]);
		const flash = models?.find(m => m.id === "gemini-3.5-flash");
		expect(flash?.requestModelId).toBe("gemini-3.5-flash-extra-low");
		expect(flash?.thinking?.effortRouting?.[Effort.High]).toBe("gemini-3-flash-agent");
		expect(flash?.thinking?.effortRouting?.[Effort.Medium]).toBe("gemini-3.5-flash-low");
		expect(flash?.thinking?.suppressWhenOff).toBe(true);
		// The 2.5 pair collapses instead of denylisting the -thinking twin.
		const flash25 = models?.find(m => m.id === "gemini-2.5-flash");
		expect(flash25?.thinking?.effortRouting?.[Effort.High]).toBe("gemini-2.5-flash-thinking");
		expect(flash25?.thinking?.effortRouting?.off).toBe("gemini-2.5-flash");
		const flash37 = models?.find(m => m.id === "gemini-3.7-flash");
		expect(flash37?.requestModelId).toBe("gemini-3.7-flash-low");
		expect(flash37?.thinking).toEqual({
			mode: "google-level",
			efforts: [Effort.Minimal, Effort.Low, Effort.Medium, Effort.High],
			requiresEffort: true,
			effortRouting: {
				minimal: "gemini-3.7-flash-low",
				low: "gemini-3.7-flash-low",
				medium: "gemini-3.7-flash-medium",
				high: "gemini-3.7-flash-high",
			},
		});
	});

	it("sends the Cloud Code Assist project in the discovery body only when known", async () => {
		const bodies: unknown[] = [];
		const recordingFetcher = Object.assign(
			(input: string | URL | Request, init?: RequestInit) => {
				if (String(input).includes(":fetchAvailableModels")) bodies.push(JSON.parse(String(init?.body)));
				return Promise.resolve(new Response(JSON.stringify(payload), { status: 200 }));
			},
			{ preconnect: fetch.preconnect },
		);

		await fetchAntigravityDiscoveryModels({
			token: "t",
			endpoint: "https://cca.test",
			projectId: "p-1",
			userAgent: "test",
			fetcher: recordingFetcher,
		});
		await fetchAntigravityDiscoveryModels({
			token: "t",
			endpoint: "https://cca.test",
			userAgent: "test",
			fetcher: recordingFetcher,
		});

		expect(bodies).toEqual([{ project: "p-1" }, {}]);
	});

	it("uses the primary daily endpoint by default", async () => {
		const requestedUrls: string[] = [];
		const defaultFetcher = Object.assign(
			(input: string | URL | Request, _init?: RequestInit) => {
				requestedUrls.push(String(input));
				return Promise.resolve(new Response(JSON.stringify(payload), { status: 200 }));
			},
			{ preconnect: fetch.preconnect },
		);

		const models = (
			await fetchAntigravityDiscoveryModels({
				token: "t",
				fetcher: defaultFetcher,
			})
		)?.models;

		const discoveryUrl = requestedUrls.find(url => url.includes("/v1internal:fetchAvailableModels"));
		expect(discoveryUrl).toBeDefined();
		expect(discoveryUrl).toContain(ANTIGRAVITY_PRIMARY_ENDPOINT);
		expect(models?.[0]?.baseUrl).toBe(ANTIGRAVITY_PRIMARY_ENDPOINT);
	});

	it("drops roster rows the backend marks disabled", async () => {
		// Antigravity lists unservable models with `disabled: true`, a
		// `MODEL_PLACEHOLDER_*` enum and `tagTitle: "Unavailable"` (e.g.
		// `gemini-4-argon-disabled` on accounts without Argon); requesting one
		// answers "Cloud Code Assist API error (404): Requested entity was not found."
		const fetcher = Object.assign(
			(input: string | URL | Request, _init?: RequestInit) =>
				Promise.resolve(
					String(input).includes(":fetchAvailableModels")
						? Response.json({
								models: {
									"gemini-4-argon-disabled": {
										displayName: "Gemini 4 Argon",
										disabled: true,
										tagTitle: "Unavailable",
										model: "MODEL_PLACEHOLDER_M421",
										supportsThinking: true,
									},
									"gemini-3.1-flash-lite": { displayName: "Gemini 3.1 Flash Lite", supportsThinking: true },
								},
							})
						: new Response("version: 2.19.1\n"),
				),
			{ preconnect: fetch.preconnect },
		);

		const models = (await fetchAntigravityDiscoveryModels({ token: "t", fetcher }))?.models;

		expect(models?.some(model => model.id.includes("argon"))).toBe(false);
		expect(models?.some(model => model.id === "gemini-3.1-flash-lite")).toBe(true);
	});

	it("folds Gemini 4 Hydrogen's four SKUs into one row that routes xhigh to the -xhigh SKU", async () => {
		const fetcher = Object.assign(
			(input: string | URL | Request, _init?: RequestInit) =>
				Promise.resolve(
					String(input).includes(":fetchAvailableModels")
						? Response.json({
								models: Object.fromEntries(
									["low", "medium", "high", "xhigh"].map(tier => [
										`gemini-4-hydrogen-${tier}`,
										{ displayName: `Gemini 4 Hydrogen (${tier})`, supportsThinking: true },
									]),
								),
							})
						: new Response("version: 2.19.1\n"),
				),
			{ preconnect: fetch.preconnect },
		);

		const models = (await fetchAntigravityDiscoveryModels({ token: "t", fetcher }))?.models;

		expect(models?.filter(model => model.id.includes("hydrogen")).map(model => model.id)).toEqual([
			"gemini-4-hydrogen",
		]);
		const hydrogen = models?.find(model => model.id === "gemini-4-hydrogen");
		expect(hydrogen?.thinking?.efforts).toEqual([Effort.Low, Effort.Medium, Effort.High, Effort.XHigh]);
		expect(hydrogen?.thinking?.effortRouting?.[Effort.XHigh]).toBe("gemini-4-hydrogen-xhigh");
		expect(hydrogen?.thinking?.effortRouting?.[Effort.Low]).toBe("gemini-4-hydrogen-low");
	});

	it("drops bundled rows the account roster does not serve, and keeps them when discovery fails", async () => {
		const roster = {
			models: {
				"claude-sonnet-4-6": { displayName: "Claude Sonnet 4.6", supportsThinking: true, maxTokens: 250_000 },
				"gemini-3.1-pro-low": { displayName: "Gemini 3.1 Pro (Low)", supportsThinking: true },
			},
		};
		const resolve = async (discovery: () => Response) => {
			const dir = await fs.mkdtemp(path.join(os.tmpdir(), "antigravity-roster-"));
			const fetcher = Object.assign(
				(input: string | URL | Request, _init?: RequestInit) =>
					Promise.resolve(
						String(input).includes(":fetchAvailableModels") ? discovery() : new Response("version: 2.19.1\n"),
					),
				{ preconnect: fetch.preconnect },
			);
			const options = googleAntigravityModelManagerOptions({
				resolveAccounts: async () => [{ accessToken: "t" }],
				fetch: fetcher,
			});
			const result = await resolveProviderModels({ ...options, cacheDbPath: path.join(dir, "models.db") }, "online");
			return result.models.map(m => m.id);
		};

		// Bundled Claude 5.5 rows 404 on accounts whose roster omits them (#14328).
		const served = await resolve(() => Response.json(roster));
		expect(served).toContain("claude-sonnet-4-6");
		expect(served).toContain("gemini-3.1-pro");
		expect(served).not.toContain("claude-sonnet-5-5");
		expect(served).not.toContain("claude-opus-5-5");
		// Image SKUs are not chat rows and stay available to the image role.
		expect(served).toContain("gemini-3-pro-image");

		const unreachable = await resolve(() => new Response("Forbidden", { status: 403 }));
		expect(unreachable).toContain("claude-sonnet-5-5");
		expect(unreachable).toContain("claude-opus-5-5");
	});

	it("drops the retired Gemini 3.5 Flash family and its recycled alias from the Antigravity roster", async () => {
		const dir = await fs.mkdtemp(path.join(os.tmpdir(), "antigravity-retired-flash-"));
		const flash = { supportsThinking: true, supportsImages: true, maxTokens: 1_048_576, maxOutputTokens: 65_536 };
		const fetcher = Object.assign(
			(input: string | URL | Request, _init?: RequestInit) =>
				Promise.resolve(
					String(input).includes(":fetchAvailableModels")
						? Response.json({
								models: {
									"gemini-3-flash": { displayName: "Gemini 3 Flash", ...flash },
									"gemini-3-flash-agent": { displayName: "Gemini 3.5 Flash (High)", ...flash },
									"gemini-3.5-flash-extra-low": { displayName: "Gemini 3.5 Flash (Low)", ...flash },
									"gemini-3.5-flash-low": { displayName: "Gemini 3.5 Flash (Medium)", ...flash },
									"gemini-3.5-flash-lite": { displayName: "Gemini 3.5 Flash Lite", ...flash },
									"gemini-3.7-flash-low": { displayName: "Gemini 3.7 Flash (Low)", ...flash },
									"gemini-3.7-flash-medium": { displayName: "Gemini 3.7 Flash (Medium)", ...flash },
									"gemini-3.7-flash-high": { displayName: "Gemini 3.7 Flash (High)", ...flash },
								},
							})
						: new Response("version: 2.19.1\n"),
				),
			{ preconnect: fetch.preconnect },
		);
		const options = googleAntigravityModelManagerOptions({
			resolveAccounts: async () => [{ accessToken: "t" }],
			fetch: fetcher,
		});
		const result = await resolveProviderModels({ ...options, cacheDbPath: path.join(dir, "models.db") }, "online");
		const ids = result.models.map(m => m.id);

		expect(ids).not.toContain("gemini-3.5-flash");
		expect(ids).not.toContain("gemini-3-flash");
		expect(ids).toContain("gemini-3.5-flash-lite");
		expect(ids).toContain("gemini-3.7-flash");
	});

	it("skips rejected Antigravity accounts while installing the healthy sibling's roster", async () => {
		const dir = await fs.mkdtemp(path.join(os.tmpdir(), "antigravity-rejected-roster-"));
		const fetcher = Object.assign(
			(input: string | URL | Request, init?: RequestInit) => {
				if (!String(input).includes(":fetchAvailableModels"))
					return Promise.resolve(new Response("version: 2.19.1\n"));
				const token = new Headers(init?.headers).get("Authorization");
				if (token === "Bearer revoked") return Promise.resolve(new Response("Unauthorized", { status: 401 }));
				if (token === "Bearer forbidden") return Promise.resolve(new Response("Forbidden", { status: 403 }));
				return Promise.resolve(
					Response.json({
						models: { "claude-opus-5-5-low": { displayName: "Claude Opus 5.5", supportsThinking: true } },
					}),
				);
			},
			{ preconnect: fetch.preconnect },
		);
		const options = googleAntigravityModelManagerOptions({
			resolveAccounts: async () => [
				{ accessToken: "revoked", accountKey: "revoked@example.com" },
				{ accessToken: "forbidden", accountKey: "forbidden@example.com" },
				{ accessToken: "healthy", accountKey: "healthy@example.com" },
			],
			endpoint: "https://cca.test",
			fetch: fetcher,
		});
		const result = await resolveProviderModels({ ...options, cacheDbPath: path.join(dir, "models.db") }, "online");
		expect(result.models.find(model => model.id === "claude-opus-5-5")?.accountAccess).toEqual({
			"healthy@example.com": {},
		});
		expect(result.models.some(model => model.id === "claude-sonnet-5-5")).toBe(false);
	});

	it("keeps the previous Antigravity catalog when a sibling fetch fails transiently", async () => {
		const dir = await fs.mkdtemp(path.join(os.tmpdir(), "antigravity-transient-roster-"));
		const fetcher = Object.assign(
			(input: string | URL | Request, init?: RequestInit) => {
				if (!String(input).includes(":fetchAvailableModels"))
					return Promise.resolve(new Response("version: 2.19.1\n"));
				if (new Headers(init?.headers).get("Authorization") === "Bearer unavailable") {
					return Promise.resolve(
						new Response("Unavailable", { status: String(input).includes(".sandbox.") ? 503 : 401 }),
					);
				}
				return Promise.resolve(Response.json({ models: { "gemini-3.1-pro-low": { supportsThinking: true } } }));
			},
			{ preconnect: fetch.preconnect },
		);
		const options = googleAntigravityModelManagerOptions({
			resolveAccounts: async () => [
				{ accessToken: "unavailable", accountKey: "unavailable@example.com" },
				{ accessToken: "healthy", accountKey: "healthy@example.com" },
			],
			fetch: fetcher,
		});
		const result = await resolveProviderModels({ ...options, cacheDbPath: path.join(dir, "models.db") }, "online");
		expect(result.models.some(model => model.id === "claude-opus-5-5")).toBe(true);
	});
});
