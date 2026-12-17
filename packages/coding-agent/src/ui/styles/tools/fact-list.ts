/**
 * `notes`, `ssh` and `board`: a pending call line (`Notes: set key`), then a status
 * head with dim facts (`✓ Notes 3 · session`) over one indented row per entry,
 * capped while collapsed under a `… N more` hint, or the error's first rows.
 */
import type { UiNode } from "@oh-my-soup/pi-tui";
import type { Block, PaintContext } from "@oh-my-soup/pi-tui/term/paint";
import { replaceTabs, truncate } from "@oh-my-soup/pi-tui/text/width";
import type { BoardTerm } from "../../tools/board";
import type { NotesTerm } from "../../tools/notes";
import type { SshTerm } from "../../tools/ssh";
import { PREVIEW_LIMITS } from "../../../utils/render-utils";
import { expandHint, statusGlyph, statusLine } from "./frame";
import { defineToolLook, isExpanded, toolProps } from "./look";

/** Paints a fact-list card titled `title`; `empty` is the row shown when the result lists nothing. */
function factListLook(title: string, empty: string): (node: UiNode, cx: PaintContext) => Block {
	return (node, cx) => {
		const props = toolProps(node);
		const term = props.term as NotesTerm | SshTerm | BoardTerm | undefined;
		if (!term) return { rows: [] };
		const theme = cx.theme;
		const width = cx.width;
		if (!term.result) {
			const glyph = theme.fg("muted", theme.symbols.symbol("status.pending"));
			return { rows: [truncate(statusLine(theme, { glyph, title, description: term.description }), width)] };
		}
		const rows = [truncate(statusLine(theme, { glyph: statusGlyph(node, cx), title, meta: term.meta }), width)];
		if (term.error !== undefined) {
			for (const line of term.error.split("\n").slice(0, PREVIEW_LIMITS.OUTPUT_COLLAPSED))
				rows.push(truncate(`  ${theme.fg("error", replaceTabs(line))}`, width));
			return { rows };
		}
		const lines = term.lines ?? [];
		if (lines.length === 0) rows.push(truncate(`  ${theme.fg("dim", empty)}`, width));
		const expanded = isExpanded(props);
		const limit = expanded ? PREVIEW_LIMITS.OUTPUT_EXPANDED : PREVIEW_LIMITS.COLLAPSED_ITEMS;
		for (const line of lines.slice(0, limit)) rows.push(truncate(`  ${theme.fg("toolOutput", line)}`, width));
		if (lines.length > limit) {
			const more = theme.fg("muted", `${theme.symbols.ellipsis} ${lines.length - limit} more`);
			rows.push(truncate(`  ${more}${expanded ? "" : ` ${expandHint(theme)}`}`, width));
		}
		return { rows };
	};
}

defineToolLook("notes", { paint: factListLook("Notes", "(no notes)"), animated: true });
defineToolLook("ssh", { paint: factListLook("SSH", "(no sessions)"), animated: true });
defineToolLook("board", { paint: factListLook("Board", "(no output)"), animated: true });
