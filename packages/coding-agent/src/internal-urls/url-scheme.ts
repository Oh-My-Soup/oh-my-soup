/**
 * Internal URL scheme syntax shared by the router, selector peeling and
 * transcript presenters.
 */

/**
 * Mutation class of a writable scheme; drives the plan-mode and device-only `write` gates.
 * - `workspace`: mutates user/external state; blocked in plan mode and device-only sessions.
 * - `sandbox`: session scratch space (local://); allowed in plan mode and device-only sessions.
 * - `coordination`: peer messaging (agent://); always allowed. `SchemeWritePolicy.cancels` grants the same per URL.
 * - `device`: tool-device dispatch (xd://); always allowed, the device enforces its own policy.
 */
export type SchemeWriteScope = "workspace" | "sandbox" | "coordination" | "device";

const URL_SCHEME_RE = /^([a-z][a-z0-9+.-]*):\/\//i;

/** Split a hierarchical `scheme://rest` URL into its lowercased scheme and the text after `://`. */
export function splitUrlScheme(input: string): { scheme: string; rest: string } | undefined {
	const match = URL_SCHEME_RE.exec(input);
	return match ? { scheme: match[1].toLowerCase(), rest: input.slice(match[0].length) } : undefined;
}
