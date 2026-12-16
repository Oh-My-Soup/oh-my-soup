import * as path from "node:path";
import { relativePathWithinNormalizedRoot } from "@oh-my-soup/pi-utils";
import { normalizeToLF, stripBom } from "../edit/normalize";
import type { EffectiveSubagentPolicy } from "../task/structured-subagent";
import type { FileChangeReport, ToolSession } from "../tools";
import { localRewards } from "./reward-owner";
import type { RewardSession } from "./reward-session";

const MAX_SOURCE_CHARS = 1024 * 1024;

/** A worker receives a callable reference, never the ledger or a way to settle a check. */
export type DelegatedChangeReporter = (
	file: string,
	beforeHash: string,
	afterHash: string,
	agent: string,
) => void | Promise<void>;

export function rewardOwner(session: ToolSession): RewardSession | undefined {
	try {
		const id = session.getSessionId?.();
		if (id && !session.isDisposed?.()) return localRewards(session, id, session.cwd);
	} catch {
		// A detached tool host must not interrupt a merge-back.
	}
}

/** Parked children can retain this callback. Don't pin the owner's session graph or follow a switch. */
function bindOwner(session: WeakRef<ToolSession>, owner: WeakRef<RewardSession>): DelegatedChangeReporter {
	return (file, before, after, agent) => {
		const host = session.deref();
		const rewards = owner.deref();
		if (host && rewards && rewardOwner(host) === rewards) rewards.recordDelegatedChange(file, before, after, agent);
	};
}

export function captureDelegatedChanges(
	session: ToolSession,
	policy: Pick<EffectiveSubagentPolicy, "isIsolated" | "preparedSession">,
): DelegatedChangeReporter | undefined {
	if (policy.isIsolated || policy.preparedSession) return;
	try {
		if (session.taskDepth) return session.onDelegatedChange;
		const owner = rewardOwner(session);
		if (owner) return bindOwner(new WeakRef(session), new WeakRef(owner));
	} catch {
		// A detached host must not prevent dispatch.
	}
}

/** Send only normalized digests. An untrackable mutation invalidates any earlier candidate. */
export function reportDelegatedChange(session: ToolSession, change: FileChangeReport): void {
	const report = session.onDelegatedChange;
	if (!report || !path.isAbsolute(change.path) || !relativePathWithinNormalizedRoot(session.cwd, change.path)) return;
	const agent = change.agent?.agent ?? session.getAgentId?.();
	if (!agent) return;
	const { before, after, tool } = change;
	const original =
		(before?.length ?? 0) <= MAX_SOURCE_CHARS
			? Bun.SHA256.hash(normalizeToLF(stripBom(before ?? "").text), "hex")
			: "";
	const trackable =
		original !== "" &&
		(change.agent ? tool === "task" : tool === "edit" || tool === "write" || tool === "ast_edit") &&
		after !== null &&
		after.length <= MAX_SOURCE_CHARS;
	const latest = trackable ? Bun.SHA256.hash(normalizeToLF(stripBom(after).text), "hex") : "";
	// Worker RPC sends the call immediately, ahead of completion. Never wait on the return trip.
	report(change.path, original, latest, agent)?.catch(() => {
		// The owner or its worker link may already be gone.
	});
}
