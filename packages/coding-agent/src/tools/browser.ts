import type { AgentToolContext, AgentToolResult, AgentToolUpdateCallback } from "@oh-my-soup/pi-agent-core";
import type { ToolSession } from "./registry";
import type { BrowserParams } from "./browser/actions";
import type { AriaSnapshotOptions } from "./browser/aria/aria-snapshot";
import { dropHeadlessTabs, setWebKitTabsShown } from "./browser/tab-supervisor";

export type { BrowserParams } from "./browser/actions";
export { createBrowserPrelude } from "./browser/host-prelude";
export { resolveBrowserKind } from "./browser/select-kind";
export type { AriaSnapshotOptions } from "./browser/aria/aria-snapshot";

/** First-use boundary for the generated Playwright ARIA evaluator bundle. */
export function buildAriaSnapshotScript(selector: string | undefined, options: AriaSnapshotOptions = {}): string {
	return require("./browser/aria/aria-snapshot").buildAriaSnapshotScript(selector, options);
}

/** First-use boundary for ARIA-ref parsing; keeps evaluator construction out of tool registration. */
export function parseAriaRefSelector(selector: string): string | null {
	return require("./browser/aria/aria-snapshot").parseAriaRefSelector(selector);
}

export { cmuxSnapshotToObservation, mapWaitUntil, resolveCmuxKind, serializeEval } from "./browser/cmux/rpc";
export { CmuxSocketClient } from "./browser/cmux/socket-client";
export * from "./browser/readable";
export * from "./browser/snapshot-plus";
export { isRelayOnly, type RelayKind, resolveRelayKind } from "./browser/relay/kind";
export { type TernKind, resolveTernKind } from "./browser/tern/kind";
export { resolveWebKitKind, type WebKitKind } from "./browser/webkit/kind";
export type { Observation, ObservationEntry } from "./browser/tab-protocol";

/**
 * Direct browser-tool facade for host callers that invoke the browser outside
 * an eval prelude. It shares the prelude implementation so both surfaces use
 * one browser lifecycle and configuration path.
 */
export class BrowserTool {
	constructor(private readonly session: ToolSession) {}

	async execute(
		toolCallId: string,
		params: BrowserParams,
		signal?: AbortSignal,
		onUpdate?: AgentToolUpdateCallback<unknown>,
		context?: AgentToolContext,
	): Promise<AgentToolResult<unknown>> {
		// First-use boundary, as in host-prelude: this barrel loads at tool registration, the browser actions only on use.
		const { invokeBrowser } = await import("./browser/actions");
		return await invokeBrowser(this.session, params, {
			session: this.session,
			toolCallId,
			signal,
			onUpdate,
			context,
		});
	}
}

/**
 * Apply `/browser headless|visible`: WebKit tabs gain or lose their window in place, the page going on untouched.
 * Camoufox and Chromium cannot change mode while running, so their managed tabs are dropped and the next open uses
 * the new mode.
 */
export async function applyBrowserModeChange(headless: boolean): Promise<void> {
	try {
		await setWebKitTabsShown(!headless);
	} finally {
		await dropHeadlessTabs();
	}
}
