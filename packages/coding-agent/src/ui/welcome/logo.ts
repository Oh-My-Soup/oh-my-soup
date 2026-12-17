/**
 * The oms brand lockup for terminals: the soup bowl (`./pixel-logo`) beside
 * the half-block `oms` wordmark, and the intro animation (a highlight
 * crossing the bowl and fading out).
 */
import type { Theme } from "@oh-my-soup/pi-tui/theme/contract";
import { SOUP_LOGO_ROWS, soupLogo } from "./pixel-logo";

/** The `oms` wordmark in half-blocks, with a blank row before the version under it. */
export const WORDMARK: readonly string[] = ["▄▀▀▄ █▀▄▀▄ ▄▀▀", "▀▄▄▀ █ █ █ ▄▄▀", ""];

/** Columns of {@link WORDMARK}. */
export const WORDMARK_WIDTH = 14;

/** Columns between the bowl and the wordmark. */
export const LOCKUP_GAP = 4;

/** Lockup row holding the version: the wordmark and version center as one block beside the bowl. */
export const VERSION_ROW = Math.floor((SOUP_LOGO_ROWS - WORDMARK.length - 1) / 2) + WORDMARK.length;

/** `logo` rows with `beside` rows centered vertically next to them, {@link LOCKUP_GAP} columns apart. */
export function lockup(logo: readonly string[], beside: readonly string[]): string[] {
	const offset = Math.floor((logo.length - beside.length) / 2);
	const gap = " ".repeat(LOCKUP_GAP);
	return logo.map((row, index) => `${row}${gap}${beside[index - offset] ?? ""}`);
}

/** Length of the intro animation. */
export const INTRO_MS = 3000;
/** Times the highlight crosses the bowl during the intro. */
const INTRO_SHINE_PASSES = 3;

/** The bowl at intro progress `progress` in [0, 1): a highlight sweep easing out; at 1, the resting bowl. */
export function introLogo(theme: Theme, progress: number): readonly string[] {
	if (progress >= 1) return soupLogo(theme);
	const eased = 1 - (1 - progress) ** 3;
	const pos = (((progress * INTRO_SHINE_PASSES) % 1) + 1) % 1;
	return soupLogo(theme, { shine: { strength: (1 - eased) ** 1.5, pos } });
}
