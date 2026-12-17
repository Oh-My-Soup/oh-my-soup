/** @jsxImportSource @oh-my-soup/pi-tui */
/**
 * Objdump: the managed LLVM object inspector. The call reads
 * `Objdump disassemble ./a.out`; the result is the tool's output under its
 * action, toned as an error when the run failed or exited non-zero.
 *
 * Terminal look: `objdump` (`src/ui/styles/tools/objdump.ts`): one line while
 * pending, then a card with an Output section.
 */
import { sanitizeText } from "@oh-my-soup/pi-utils";
import { shortenHome } from "@oh-my-soup/pi-tui/text/sanitize";
import type { TspSpan } from "@oh-my-soup/pi-wire";
import { sanitizeDisplayLines } from "../../utils/render-utils";
import { singleLine } from "../../utils/text-width";
import type { ToolPresenter, ToolView } from "./contract";
import { resultText } from "./default";
import { registerToolPresenter } from "./registry";

export interface ObjdumpArgs {
	readonly action?: unknown;
	readonly file?: unknown;
}

export interface ObjdumpDetails {
	readonly action?: string;
	readonly exitCode?: number | null;
}

/** Terminal facts of the `objdump` look. */
export type ObjdumpTerm = {
	readonly look: "objdump";
	readonly result?: boolean;
	/** `disassemble ./a.out` (call line). */
	readonly description: string;
	/** The action alone (card head). */
	readonly action: string;
	readonly output?: string;
};

/** Body rows shown while collapsed. */
const OUTPUT_PREVIEW = 12;

function label(description: string): TspSpan[] {
	const spans: TspSpan[] = [{ s: "toolTitle strong", t: "Objdump" }];
	if (description) spans.push({ t: " " }, { s: "muted", t: description });
	return spans;
}

export const objdumpPresenter: ToolPresenter<ObjdumpArgs, ObjdumpDetails> = {
	inline: true,
	merge: true,
	call(args) {
		const action = typeof args.action === "string" ? singleLine(sanitizeText(args.action)) : "request";
		const file = typeof args.file === "string" ? singleLine(sanitizeText(shortenHome(args.file))) : "";
		const description = file ? `${action} ${file}` : action;
		return {
			label: label(description),
			term: { look: "objdump", action, description } satisfies ObjdumpTerm,
		};
	},
	result(result, _state, args): ToolView {
		const details = result.details;
		const action = singleLine(
			sanitizeText(typeof args?.action === "string" ? args.action : (details?.action ?? "request")),
		);
		const failed = result.isError === true || (details !== undefined && details.exitCode !== 0);
		const output = sanitizeDisplayLines(resultText(result)).join("\n").trimEnd();
		return {
			label: label(action),
			...(failed ? { tone: "error" as const } : {}),
			preview: { lines: OUTPUT_PREVIEW },
			body: output ? <ansi text={output} /> : <text spans={[{ s: "muted", t: "No output" }]} wrap="word" />,
			term: { look: "objdump", result: true, action, description: action, output } satisfies ObjdumpTerm,
		};
	},
};

registerToolPresenter("objdump", objdumpPresenter);
