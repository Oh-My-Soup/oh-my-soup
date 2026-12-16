import { isDeepStrictEqual } from "node:util";
import { Effort } from "@oh-my-soup/pi-catalog/effort";
import {
	clampThinkingLevelForModel,
	defaultSupportedEffort,
	getSupportedEfforts,
} from "@oh-my-soup/pi-catalog/model-thinking";
import { modelsAreEqual } from "@oh-my-soup/pi-catalog/models";
import type { Model } from "@oh-my-soup/pi-catalog/types";
import { concreteThinkingLevel, shouldDisableReasoning, toReasoningEffort } from "@oh-my-soup/pi-tui/thinking";
import { resolveModelRoleValue, type RoleChainCandidate } from "../config/model-resolver";
import type { Settings } from "../config/settings";

export type MemoryRoute = Pick<RoleChainCandidate, "model" | "thinkingLevel">;

export interface MemoryReview extends MemoryRoute {
	role: "slow" | "memory";
}

function sameEndpoint(a: Model, b: Model): boolean {
	if (a.provider !== b.provider || a.api !== b.api || a.baseUrl !== b.baseUrl || a.transport !== b.transport) {
		return false;
	}
	// A gateway's upstream pin is part of the destination, not just the gateway URL.
	for (const key of ["openRouterRouting", "vercelGatewayRouting"] as const) {
		const left = (a as Model<"openai-completions">).compat?.[key];
		const right = (b as Model<"openai-completions">).compat?.[key];
		if (!isDeepStrictEqual(left, right)) return false;
	}
	return true;
}

function fastEffort({ model, thinkingLevel }: MemoryRoute): Effort | undefined {
	const level = concreteThinkingLevel(thinkingLevel);
	const requested = toReasoningEffort(level);
	if (requested) return clampThinkingLevelForModel(model, requested);
	if (model.thinking?.requiresEffort && !model.thinking.suppressWhenOff) return defaultSupportedEffort(model);
	return shouldDisableReasoning(level) ? undefined : model.thinking?.defaultLevel;
}

/** Only an explicit slow selection can change models. Never inherit default or use the slow retry chain. */
export function resolveMemoryReview(
	fast: MemoryRoute,
	settings: Settings,
	available: Model[],
): MemoryReview | undefined {
	const { model } = fast;
	if (model.api === "local-inference") return undefined;
	const slow = resolveModelRoleValue(settings.getModelRole("slow"), available, { settings });
	const configured = slow.model && sameEndpoint(model, slow.model) ? slow.model : undefined;
	const level = configured && concreteThinkingLevel(slow.thinkingLevel);
	const requested = toReasoningEffort(level);
	if (configured && (configured.requestModelId ?? configured.id) !== (model.requestModelId ?? model.id)) {
		const thinkingLevel =
			level ?? (!configured.thinking?.unverified ? clampThinkingLevelForModel(configured, Effort.High) : undefined);
		return { model: configured, thinkingLevel, role: "slow" };
	}

	// Keep the exact fast model (including any pinned upstream) when raising its effort.
	if (!available.some(candidate => modelsAreEqual(candidate, model) && candidate.baseUrl === model.baseUrl)) {
		return undefined;
	}
	if (shouldDisableReasoning(level) || (!requested && model.thinking?.unverified)) return undefined;
	const efforts = getSupportedEfforts(model);
	const current = fastEffort(fast);
	const rank = current ? efforts.indexOf(current) : -1;
	const target = clampThinkingLevelForModel(model, requested ?? Effort.High);
	if (!target) return undefined;
	const next = !requested && efforts.indexOf(target) <= rank ? efforts[rank + 1] : target;
	if (!next || efforts.indexOf(next) <= rank) return undefined;
	const map = model.thinking?.effortMap;
	if (current && (map?.[current] ?? current) === (map?.[next] ?? next)) return undefined;
	return { model, thinkingLevel: next, role: configured ? "slow" : "memory" };
}
