import { MAIN_AGENT_ID } from "@oh-my-soup/pi-tui/overlays/agent-hub-types";
import { normalizePathForComparison } from "@oh-my-soup/pi-utils";
import type { ToolSession } from "../tools";
import type { RewardSession } from "./reward-session";
import type { MnemopiSessionState } from "./state";

/** Recheck the captured tool owner after async work, including advisor and worker boundaries. */
export function localRewards(
	session: ToolSession,
	sessionId: string,
	cwd: string,
	expectedState?: MnemopiSessionState,
): RewardSession | undefined {
	try {
		if (
			session.taskDepth ||
			session.seanceSourceArtifactsDir ||
			session.getClientBridge?.() ||
			(session.getAgentId?.() ?? MAIN_AGENT_ID) !== MAIN_AGENT_ID ||
			session.getSessionId?.() !== sessionId ||
			session.cwd !== cwd
		) {
			return;
		}
		const state = session.getMnemopiSessionState?.();
		if (!state || (expectedState && state !== expectedState) || state.aliasOf || state.sessionId !== sessionId)
			return;
		const project = state.session.sessionManager?.getCwd?.() || state.session.settings?.getCwd?.();
		if (!project || (project !== cwd && normalizePathForComparison(project) !== normalizePathForComparison(cwd)))
			return;
		return state.rewards;
	} catch {
		// A detached tool host or unavailable memory must not interrupt recall or verification.
		return undefined;
	}
}
