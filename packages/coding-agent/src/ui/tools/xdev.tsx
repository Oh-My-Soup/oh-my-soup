/** @jsxImportSource @oh-my-soup/pi-tui */
/**
 * Tool devices: `write xd://<tool>` dispatches a mounted tool, and the write
 * result records the dispatch (`details.xdev`). The write card stands for the
 * device:
 *
 * - while the call streams and until it executes, a `queued <label>` card with
 *   the decoded args (an exclusive write can sit complete while an earlier call
 *   still runs, so a stalled card must not look like a hung tool);
 * - once it executes, the device tool's own presenter (fed the decoded args),
 *   a mounted tool's row-drawing hooks, or the generic card;
 * - a help request (`?`, `help`, empty) as the device's docs under its label;
 * - plain-text devices (`resolve`, `reject`, `propose`, `report_issue`) as one
 *   head line with the first line of their text.
 *
 * Terminal look: `tool-command` (`src/ui/styles/tools/tool-command.ts`), which
 * paints the wrapped tool's look, its hooks' rows or the generic card.
 */
import { parseStreamingJson } from "@oh-my-soup/pi-utils";
import type { XdevRenderDispatch } from "../../tools/details/xdev";
import { REPORT_ISSUE_DEVICE_NAME } from "../../tools/details/report-tool-issue";
import { isResolutionDeviceName, PROPOSE_DEVICE_NAME, REJECT_DEVICE_NAME } from "../../tools/details/resolve";
import { cleanText } from "./agent-common";
import type { ToolActivity, ToolResult, ToolView, ToolViewState } from "./contract";
import { defaultPresenter, resultText } from "./default";
import { opIcon } from "./eval-status";
import { labelPresenter } from "./propose";
import { toolPresenter } from "./registry";
import { type ToolCommandResolver, type ToolCommandTerm, toolCommandLabel, toolCommandView } from "./tool-command";

/** Host lookup of a device's mounted tool (label, presenter, row hooks); same shape as a tool command's. */
export type XdevResolver = ToolCommandResolver;

/** The render-context key under which the tool block hands the write presenter its {@link XdevResolver}. */
export const XDEV_RESOLVER_CONTEXT_KEY = "resolveXdevMounted";

/** The device resolver the tool block threads to the write presenter, if any. */
export function xdevResolverOf(state: ToolViewState): XdevResolver | undefined {
	const resolve = state.renderContext?.[XDEV_RESOLVER_CONTEXT_KEY];
	return typeof resolve === "function" ? (resolve as XdevResolver) : undefined;
}

/** Decode the (possibly partially streamed) device payload into display args. */
function decodeArgs(content: unknown): Record<string, unknown> {
	if (typeof content !== "string" || content.length === 0) return {};
	const parsed = parseStreamingJson<Record<string, unknown>>(content);
	const args: Record<string, unknown> = parsed && typeof parsed === "object" ? { ...parsed } : {};
	args.__partialJson = content;
	return args;
}

/** Title of a plain-text device's call line, when `name` is one. */
function plainDeviceTitle(name: string): string | undefined {
	if (name === REPORT_ISSUE_DEVICE_NAME) return "Report Tool Issue";
	if (!isResolutionDeviceName(name)) return undefined;
	return name === PROPOSE_DEVICE_NAME ? "Propose" : name === REJECT_DEVICE_NAME ? "Reject" : "Resolve";
}

/** Salient inner-arg keys for the compact activity line: the verb first, then its object. */
const ACTIVITY_VERB_KEYS = ["action", "op", "command"] as const;
const ACTIVITY_OBJECT_KEYS = ["query", "symbol", "path", "file", "pattern", "url", "name"] as const;

/**
 * Compact `label · verb object` activity of a device write, so a squeezed
 * transcript row reads `LSP · references foo` instead of `Write · xd://lsp`.
 * Prose payloads (resolution devices, report_issue) show their first line.
 */
export function xdevActivity(name: string, content: unknown, resolve?: XdevResolver): ToolActivity {
	const args = decodeArgs(content);
	const pick = (keys: readonly string[]): string | undefined => {
		for (const key of keys) {
			const value = args[key];
			if (typeof value === "string" && value.length > 0) return value.split("\n", 1)[0];
		}
		return undefined;
	};
	let detail = [pick(ACTIVITY_VERB_KEYS), pick(ACTIVITY_OBJECT_KEYS)].filter(Boolean).join(" ");
	if (!detail && typeof content === "string" && !content.trimStart().startsWith("{"))
		detail = content.trim().split("\n", 1)[0] ?? "";
	const label = toolCommandLabel(name, resolve?.(name));
	return detail ? { label, detail: cleanText(detail) } : { label };
}

/** Facts of the `tool-command` look shared by every device card. */
function deviceTerm(name: string, label: string, args: Record<string, unknown>, isError: boolean) {
	return {
		look: "tool-command",
		exitCode: isError ? 1 : 0,
		commandLabel: label,
		icon: opIcon(name),
		args,
	} as const;
}

/** The generic call card under `label` (a queued device, or one whose tool draws no call). */
function genericCard(name: string, label: string, args: Record<string, unknown>, state: ToolViewState): ToolView {
	const view = defaultPresenter.call?.(args, { ...state, renderContext: { ...state.renderContext, label } }) ?? {};
	return {
		...view,
		term: {
			...deviceTerm(name, label, args, false),
			mode: "view",
			inner: "default",
		} satisfies ToolCommandTerm,
	};
}

/**
 * The call view of `write xd://<name>` while its payload streams or waits to
 * run; `undefined` until the payload starts (the path is not settled before).
 */
export function xdevCallView(
	name: string,
	content: unknown,
	state: ToolViewState,
	resolve?: XdevResolver,
): ToolView | undefined {
	if (content === undefined) return undefined;
	const plainTitle = plainDeviceTitle(name);
	// The label presenter shows the first line of its `text` field.
	if (plainTitle) return labelPresenter(plainTitle, "text").call?.({ text: content }, state);
	const mounted = resolve?.(name);
	const label = toolCommandLabel(name, mounted);
	const args = decodeArgs(content);
	const { __partialJson: _partial, ...shown } = args;
	if (!state.executionStarted) return genericCard(name, `queued ${label}`, shown, { ...state, isPartial: true });
	const presenter = mounted?.presenter ?? toolPresenter(name);
	const view = presenter?.call?.(args, state);
	if (!view) return genericCard(name, label, shown, state);
	return {
		...view,
		...(view.inline === undefined && presenter?.inline ? { inline: true } : {}),
		term: {
			...view.term,
			...deviceTerm(name, label, shown, false),
			mode: "view",
			inner: (view.term?.look as string | undefined) ?? name,
		},
	};
}

/** The result view of a `write xd://<tool>` dispatch: the device tool's own result card. */
export function xdevResultView(
	dispatch: XdevRenderDispatch,
	result: ToolResult,
	state: ToolViewState,
	resolve?: XdevResolver,
): ToolView {
	const output = resultText(result);
	const isError = result.isError === true;
	if (dispatch.mode === "help") {
		const label = toolCommandLabel(dispatch.tool, resolve?.(dispatch.tool));
		return {
			head: { title: label, target: "help", targetKind: "text" },
			...(isError ? { tone: "error" as const } : {}),
			body: output ? <text spans={[{ s: "toolOutput", t: cleanText(output) }]} wrap="word" /> : undefined,
			term: {
				...deviceTerm(dispatch.tool, label, {}, isError),
				mode: "view",
				inner: "default",
			} satisfies ToolCommandTerm,
		};
	}
	const view = toolCommandView(
		{
			dispatch: {
				tool: dispatch.tool,
				mode: "execute",
				exitCode: isError ? 1 : 0,
				...(dispatch.args ? { args: dispatch.args } : {}),
				inner: dispatch.inner,
			},
			output,
			resolveMounted: resolve,
		},
		state,
	);
	const presenter = dispatch.args ? (resolve?.(dispatch.tool)?.presenter ?? toolPresenter(dispatch.tool)) : undefined;
	return view.inline === undefined && presenter?.inline ? { ...view, inline: true } : view;
}
