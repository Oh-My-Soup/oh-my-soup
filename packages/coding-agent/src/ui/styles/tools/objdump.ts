/** The `objdump` look: a pending one-liner, or a card with the capped output under an Output section. */
import type { UiNode } from "@oh-my-soup/pi-tui";
import type { Block, PaintContext } from "@oh-my-soup/pi-tui/term/paint";
import { replaceTabs, wrap } from "@oh-my-soup/pi-tui/text/width";
import type { ObjdumpTerm } from "../../tools/objdump";
import { PREVIEW_LIMITS } from "../../../utils/render-utils";
import { expandHint, frameRows, isActive, statusGlyph } from "./frame";
import { defineToolLook, isExpanded, toolProps } from "./look";

function paintObjdump(node: UiNode, cx: PaintContext): Block {
	const props = toolProps(node);
	const term = props.term as ObjdumpTerm | undefined;
	if (!term) return { rows: [] };
	const theme = cx.theme;
	if (!term.result) {
		const glyph = theme.fg("muted", theme.symbols.symbol("status.pending"));
		return {
			rows: wrap(`${glyph} ${theme.fg("accent", "Objdump")}: ${theme.fg("muted", term.description)}`, cx.width),
		};
	}
	const expanded = isExpanded(props);
	const all = term.output ? term.output.split("\n").map(line => replaceTabs(line)) : ["No output"];
	const lines = all.slice(0, expanded ? PREVIEW_LIMITS.EXPANDED_LINES : PREVIEW_LIMITS.COLLAPSED_LINES);
	const hidden = all.length - lines.length;
	if (hidden > 0) {
		const more = theme.fg("muted", `${theme.symbols.ellipsis} ${hidden} more lines `);
		lines.push(`${more}${expanded ? "" : expandHint(theme)}`);
	}
	// A nonzero exit is not a tool error, so the presenter marks it with the error tone.
	const failed = props.tone === "error" && !isActive(props);
	const glyph = failed ? theme.fg("error", theme.symbols.symbol("status.error")) : statusGlyph(node, cx);
	return {
		rows: frameRows(theme, cx.width, {
			head: `${glyph} Objdump ${term.action}`,
			sections: [{ label: "Output", lines }],
			border: props.tone === "error" ? "error" : isActive(props) ? "accent" : "dim",
		}),
	};
}

defineToolLook("objdump", { paint: paintObjdump, margin: true, animated: true });
