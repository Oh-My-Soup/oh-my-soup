import type { ToolLoadMode } from "@oh-my-soup/pi-agent-core";

/**
 * Built-in tools whose classes declare `loadMode = "essential"`: always top-level. `read`/`write` are the
 * `xd://` transport (`read xd://` lists devices, `write xd://<tool>` executes them), so demoting them under
 * xdev makes every mounted device unreachable; `bash` carries the opt-in tool commands and `read` serves
 * `help://` docs. Kept in sync with the classes by `essential-tools.test.ts`.
 */
export const ESSENTIAL_BUILTIN_TOOL_NAMES: Record<string, true> = {
	read: true,
	write: true,
	bash: true,
	edit: true,
	glob: true,
	find: true,
	eval: true,
	task: true,
	notes: true,
	wait: true,
	learn: true,
	manage_skill: true,
	context_notes: true,
	new_context: true,
};

/**
 * A tool's load mode at an adapter boundary (extension, SDK, RPC): `declared` wins; otherwise essential
 * built-ins stay `"essential"` so a UI-only re-register never demotes them and, with `tools.xdev` on,
 * unmounts them from the top-level schema (issue #5764).
 */
export function defaultLoadModeForToolName(name: string, declared?: ToolLoadMode): ToolLoadMode {
	if (declared) return declared;
	return name in ESSENTIAL_BUILTIN_TOOL_NAMES ? "essential" : "discoverable";
}
