/** @jsxImportSource @oh-my-soup/pi-tui */
/**
 * Board: posts, claims and queries on the shared directory boards. The call
 * reads `Board post Title sym path`; the result names the op and shows the
 * tool's text, one sanitized, tab-free, home-shortened row per line, or the
 * error.
 *
 * Terminal look: `board` (`src/ui/styles/tools/fact-list.ts`).
 */
import { sanitizeText } from "@oh-my-soup/pi-utils";
import type { TspSpan } from "@oh-my-soup/pi-wire";
import { replaceTabs } from "@oh-my-soup/pi-tui/text/width";
import type { BoardToolDetails } from "../../tools/board";
import { shortenEmbeddedPaths, shortenPath } from "../../utils/render-utils";
import type { ToolPresenter, ToolView } from "./contract";
import { resultText } from "./default";
import { registerToolPresenter } from "./registry";

export interface BoardArgs {
	readonly op?: unknown;
	readonly title?: unknown;
	readonly symbol?: unknown;
	readonly path?: unknown;
}

/** Terminal facts of the `board` look. */
export type BoardTerm = {
	readonly look: "board";
	readonly result?: boolean;
	/** The call line after the title (`post Title sym path`). */
	readonly description?: string;
	/** Result facts after the title: the op. */
	readonly meta?: readonly string[];
	/** One row per line of the tool's text. */
	readonly lines?: readonly string[];
	readonly error?: string;
};

/** Rows shown while collapsed. */
const BOARD_PREVIEW = 8;

/** One display line: controls stripped, tabs expanded, home paths shortened, no line breaks. */
function displayLine(value: string): string {
	return shortenEmbeddedPaths(replaceTabs(sanitizeText(value))).replace(/[\r\n]/g, " ");
}

function label(...parts: (string | undefined)[]): TspSpan[] {
	const spans: TspSpan[] = [{ s: "toolTitle strong", t: "Board" }];
	for (const part of parts) if (part) spans.push({ t: " " }, { s: "muted", t: part });
	return spans;
}

export const boardPresenter: ToolPresenter<BoardArgs, BoardToolDetails> = {
	inline: true,
	merge: true,
	call(args) {
		const description = [args.op, args.title, args.symbol, args.path]
			.filter((value): value is string => typeof value === "string")
			.map(value => displayLine(shortenPath(value)))
			.join(" ");
		return {
			label: label(description),
			term: { look: "board", description } satisfies BoardTerm,
		};
	},
	result(result): ToolView {
		const op = result.details?.op;
		const meta = op ? [displayLine(op)] : [];
		const lines = resultText(result).split(/\r?\n/).map(displayLine);
		while (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
		if (result.isError) {
			const message = lines.join("\n") || "Board operation failed";
			return {
				label: label(...meta),
				tone: "error",
				body: <text role="oms.tool.error" spans={[{ s: "error", t: message }]} wrap="word" />,
				term: { look: "board", result: true, meta, error: message } satisfies BoardTerm,
			};
		}
		return {
			label: label(...meta),
			preview: { lines: BOARD_PREVIEW },
			body:
				lines.length > 0 ? (
					<text spans={[{ s: "toolOutput", t: lines.join("\n") }]} wrap="word" />
				) : (
					<text spans={[{ s: "dim", t: "(no output)" }]} wrap="word" />
				),
			term: { look: "board", result: true, meta, lines } satisfies BoardTerm,
		};
	},
};

registerToolPresenter("board", boardPresenter);
