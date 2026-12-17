/**
 * Terminal look of the setup wizard (`oms.setup`), a full-screen frame:
 *
 * - a scene (`oms.setup.scene`): the head — the soup bowl with `oms`,
 *   "Setup step N of M", the title and subtitle beside it where the screen
 *   is wide and tall enough, else that text alone — then the body (indented
 *   four cells, at least 20 wide, cut with an ellipsis where the screen is
 *   narrower), and the key hints on the last row. Too few rows for a body:
 *   the head alone, cut to the screen. Right after the splash the frame
 *   dissolves in over it, top to bottom.
 * - the outro (`oms.setup.outro`): the bowl (where it fits) with a fading
 *   highlight, "Setup saved", and a bar filling over the outro's length, on
 *   a starfield.
 * - done: blank rows.
 */
import type { UiNode } from "@oh-my-soup/pi-tui";
import { type Block, defineRolePainter, type Hit, type PaintContext } from "@oh-my-soup/pi-tui/term/paint";
import { defineRoleWidget } from "@oh-my-soup/pi-tui/term/widgets";
import { spaces, truncate, wrap } from "@oh-my-soup/pi-tui/text/width";
import { SOUP_LOGO_ROWS, SOUP_LOGO_WIDTH, soupLogo } from "../../welcome/pixel-logo";
import { centered, splashRows, starRow } from "./splash";

/** Terminal facts of the wizard root. */
export type WizardTerm = { readonly rows: number };

/** Terminal facts of a scene frame. */
export type SceneFrameTerm = {
	readonly title: string;
	readonly subtitle?: string;
	/** "Setup step N of M". */
	readonly step: string;
	/** Key hints on the last row. */
	readonly footer: string;
	/** The splash dissolving into the frame: from when, for how long, and when the splash started. */
	readonly dissolve: { readonly from: number; readonly ms: number; readonly splashStart: number };
};

/** Terminal facts of the outro: when it began and how long it lasts. */
export type OutroTerm = { readonly at: number; readonly ms: number };

/** Narrowest a scene body is laid out. */
const MIN_BODY_WIDTH = 20;
/** Cells the body is indented (and between the bowl and the text beside it). */
const BODY_INDENT = 4;
/** Fewest screen rows a head with the bowl needs, keeping room for a scene's choices. */
const BOWL_HEAD_MIN_ROWS = SOUP_LOGO_ROWS + 10;

function termOf<T>(node: UiNode): T | undefined {
	return (node.props() as { term?: T }).term;
}

/** Whether a scene head sets the bowl beside its text on a `width` × `height` screen. */
function headHasBowl(width: number, height: number): boolean {
	const content = Math.max(MIN_BODY_WIDTH, width - BODY_INDENT * 2);
	return content >= SOUP_LOGO_WIDTH + BODY_INDENT + MIN_BODY_WIDTH && height >= BOWL_HEAD_MIN_ROWS;
}

/**
 * Rows a scene head takes on a screen `height` rows tall: blank, the bowl
 * rows (text beside them), blank; or, too short for the bowl, blank, brand,
 * step counter, blank, title, [subtitle], blank. A narrow screen tall enough
 * for the bowl drops it too, so this is the most the head takes there.
 */
export function sceneHeadRows(height: number, subtitle: boolean): number {
	return height >= BOWL_HEAD_MIN_ROWS ? SOUP_LOGO_ROWS + 2 : 6 + (subtitle ? 1 : 0);
}

/** The scene frame's head rows: the bowl with the brand, step counter, title and subtitle beside it, or the text alone. */
function headRows(cx: PaintContext, term: SceneFrameTerm, height: number): string[] {
	const { theme, width } = cx;
	const indent = spaces(BODY_INDENT);
	const room = Math.max(1, width - BODY_INDENT);
	const brand = theme.style("strong", theme.fg("accent", "oms"));
	const step = theme.fg("muted", term.step);
	const heading = [theme.style("strong", term.title), ...(term.subtitle ? [theme.fg("muted", term.subtitle)] : [])];
	if (headHasBowl(width, height)) {
		// Text beside the taller bowl keeps 24-row terminals room for a scene's choices.
		const besideWidth = Math.max(MIN_BODY_WIDTH, width - BODY_INDENT * 2) - SOUP_LOGO_WIDTH - BODY_INDENT;
		const beside = [brand, step, "", ...heading].flatMap(line => (line === "" ? [""] : wrap(line, besideWidth)));
		const logo = soupLogo(theme);
		const count = Math.max(logo.length, beside.length);
		const offset = Math.max(0, Math.floor((count - beside.length) / 2));
		const rows = [""];
		for (let index = 0; index < count; index++) {
			const line = `${logo[index] ?? spaces(SOUP_LOGO_WIDTH)}${indent}${beside[index - offset] ?? ""}`;
			rows.push(`${indent}${truncate(line, room)}`);
		}
		rows.push("");
		return rows;
	}
	const rows = ["", centered(brand, width), centered(step, width), ""];
	for (const line of heading) rows.push(`${indent}${truncate(line, room)}`);
	rows.push("");
	return rows;
}

/** The body's rows: laid out at least {@link MIN_BODY_WIDTH} wide, cut to the screen, indented. */
function bodyRows(cx: PaintContext, body: UiNode): { rows: string[]; hits: Hit[] } {
	const layout = Math.max(MIN_BODY_WIDTH, cx.width - BODY_INDENT * 2);
	const room = Math.max(1, cx.width - BODY_INDENT);
	const block = cx.paint(body, layout);
	const indent = " ".repeat(BODY_INDENT);
	const rows = block.rows.map(row => (row === "" ? "" : `${indent}${truncate(row, room)}`));
	const hits = (block.hits ?? []).map(hit => ({ ...hit, col: hit.col + BODY_INDENT }));
	return { rows, hits };
}

function paintScene(node: UiNode, cx: PaintContext): Block {
	const term = termOf<SceneFrameTerm>(node);
	const height = cx.height ?? 30;
	if (!term) return { rows: [] };
	const head = headRows(cx, term, height);
	const budget = height - head.length - 2;
	if (budget < 1) return { rows: head.slice(0, height) };
	const body = node.children().find(child => child.key()?.startsWith("body:"));
	const { rows: content, hits } = body ? bodyRows(cx, body) : { rows: [], hits: [] };
	const rows = [...head, ...content.slice(0, budget)];
	while (rows.length < height - 1) rows.push("");
	rows.push(centered(cx.theme.fg("dim", term.footer), cx.width));
	const frameHits = hits.map(hit => ({ ...hit, row: hit.row + head.length }));
	// Dissolve: rows of the frame replace the splash from the top while it plays.
	const { from, ms, splashStart } = term.dissolve;
	const elapsed = cx.reduceMotion ? ms : cx.now() - from;
	if (elapsed >= 0 && elapsed < ms) {
		const splash = splashRows(cx.theme, cx.width, height, cx.now() - splashStart);
		const shown = Math.floor((elapsed / ms) * height);
		return { rows: rows.map((row, y) => (y < shown ? row : splash[y]!)), hits: frameHits };
	}
	return { rows, hits: [{ row: 0, col: 0, width: cx.width, height, node }, ...frameHits] };
}

defineRolePainter("col", "oms.setup.scene", paintScene);

/** The body col: the scene body as it paints itself. */
defineRolePainter("col", "oms.setup.body", (node, cx): Block => {
	const child = node.children()[0];
	return child ? cx.paint(child, cx.width) : { rows: [] };
});

function paintOutro(node: UiNode, cx: PaintContext): Block {
	const term = termOf<OutroTerm>(node);
	const { theme, width } = cx;
	const height = cx.height ?? 30;
	const elapsed = Math.max(0, cx.now() - (term?.at ?? 0));
	const progress = Math.min(1, elapsed / (term?.ms ?? 1));
	const content: string[] = [];
	if (width >= SOUP_LOGO_WIDTH && height >= SOUP_LOGO_ROWS + 6) {
		const shine = cx.reduceMotion || progress >= 1 ? undefined : { pos: (progress * 2) % 1, strength: 1 - progress };
		for (const row of soupLogo(theme, { shine })) content.push(centered(row, width));
		content.push("");
	}
	content.push(centered(theme.fg("success", `${theme.symbols.symbol("status.success")} Setup saved`), width));
	content.push(centered(theme.fg("muted", "Handing off to the normal CLI…"), width));
	content.push("");
	const barWidth = Math.max(1, width - BODY_INDENT * 2);
	const filled = Math.max(1, Math.min(barWidth, Math.round(progress * barWidth)));
	content.push(
		`${" ".repeat(BODY_INDENT)}${theme.fg("accent", "━".repeat(filled))}${theme.fg("dim", "─".repeat(barWidth - filled))}`,
	);
	const top = Math.max(0, Math.floor((height - content.length) / 2));
	const t = cx.reduceMotion ? 0 : cx.now();
	const rows: string[] = [];
	for (let y = 0; y < height; y++) {
		const at = y - top;
		rows.push(at >= 0 && at < content.length ? content[at]! : starRow(theme, y, width, t, 11));
	}
	return { rows, hits: [{ row: 0, col: 0, width, height, node, act: "continue" }] };
}

defineRolePainter("col", "oms.setup.outro", paintOutro);

/** The wizard root: its phase's frame at the screen's size. */
defineRolePainter("col", "oms.setup", (node, cx): Block => {
	const term = termOf<WizardTerm>(node);
	const height = term?.rows ?? cx.height ?? 30;
	const child = node.children()[0];
	const block = child ? cx.paint(child, cx.width, height) : { rows: [] };
	const rows = block.rows.slice(0, height);
	while (rows.length < height) rows.push("");
	return { rows, ...(block.hits ? { hits: block.hits } : {}) };
});

/** The wheel over a scene frame goes to the wizard (which scrolls the scene). */
defineRoleWidget("col", "oms.setup.scene", {
	mouse(_node, mouse, _at, cx) {
		if (mouse.action !== "press" || (mouse.button !== "wheel-up" && mouse.button !== "wheel-down")) return false;
		cx.emit({ type: "action", key: cx.keypath, act: mouse.button, mods: [] });
		return true;
	},
});
