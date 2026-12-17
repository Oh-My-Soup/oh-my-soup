import type { ToolTier } from "@oh-my-soup/pi-agent-core";

/** One `write xd://<tool>` dispatch, as recorded on the write result (`details.xdev`). */
export interface XdevRenderDispatch {
	tool: string;
	mode: "help" | "execute";
	args?: Record<string, unknown>;
	tier?: ToolTier;
	/** Details object returned by the dispatched tool. */
	inner?: unknown;
}
