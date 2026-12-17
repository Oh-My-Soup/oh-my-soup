/** Command name for applying a staged action. */
export const RESOLVE_COMMAND_NAME = "resolve";

/** Command name for discarding a staged action. */
export const REJECT_COMMAND_NAME = "reject";

/** Command name for submitting a plan. */
export const PROPOSE_COMMAND_NAME = "propose";

/** Names of the staged-action commands. */
export type ResolutionCommandName =
	| typeof RESOLVE_COMMAND_NAME
	| typeof REJECT_COMMAND_NAME
	| typeof PROPOSE_COMMAND_NAME;

/** Device name (`xd://resolve`) for applying a staged action. */
export const RESOLVE_DEVICE_NAME = "resolve";

/** Device name (`xd://reject`) for discarding a staged action. */
export const REJECT_DEVICE_NAME = "reject";

/** Device name (`xd://propose`) for submitting a plan. */
export const PROPOSE_DEVICE_NAME = "propose";

/** Plain-text staged-action device names. */
export type ResolutionDeviceName = typeof RESOLVE_DEVICE_NAME | typeof REJECT_DEVICE_NAME | typeof PROPOSE_DEVICE_NAME;

/** Whether an `xd://` device name is one of the plain-text resolution devices. */
export function isResolutionDeviceName(name: string): name is ResolutionDeviceName {
	return name === RESOLVE_DEVICE_NAME || name === REJECT_DEVICE_NAME || name === PROPOSE_DEVICE_NAME;
}

/** Resolution applied to a staged action. */
export type ResolveAction = "apply" | "discard";

/** Details payload carried on a resolve/reject result (and on its `XdevDispatch.inner` / `ToolCommandDispatch.inner`). */
export interface ResolveDetails {
	action: ResolveAction;
	reason: string;
	sourceToolName?: string;
	label?: string;
	sourceResultDetails?: unknown;
}

/** Invoker input for queued pending-preview handlers. */
export interface ResolveInvocation {
	action: ResolveAction;
	reason: string;
}
