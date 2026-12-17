/**
 * The soup-bowl brand logo: palette-indexed pixel art drawn as half-block rows
 * on a terminal and as a theme-colored SVG blob natively. Colors come from the
 * theme's `welcomeLogo*` keys (the brand soup colors unless a theme sets them).
 */
import { registerBlob } from "@oh-my-soup/pi-tui/native/blobs";
import { type ColorDepth, bgSgr, fgSgr } from "@oh-my-soup/pi-tui/theme/color";
import { type Theme, themeCacheId } from "@oh-my-soup/pi-tui/theme/contract";
import { hexToRgb, type RGB } from "@oh-my-soup/pi-utils/color";

/** A white highlight band: `strength` in [0, 1] at diagonal position `pos`. */
export interface ShineConfig {
	readonly strength: number;
	readonly pos: number;
}

export interface SoupLogoOptions {
	readonly scale?: 1 | 2;
	readonly shine?: ShineConfig;
}

/**
 * Palette-indexed pixel rows of the logo. Each character is a palette symbol
 * (`.` = transparent); rows render two pixels per terminal cell via half
 * blocks, so 20 pixel rows paint as 10 text rows at scale 1.
 */
const GRID: readonly string[] = [
	"..........BDBB..........",
	".......BBBBBBDBBB.......",
	"......BBBBBBBBBBBB......",
	".....BDBBOOBBOBBOBD.....",
	"....BBBBOBBOBOBBOBBD....",
	"...BBBBBOBBOBOOOOBBBB...",
	"...BBBBBOBBOBOBBOBBBB...",
	"...DBBBBBOOBBOBBOBBBB...",
	"..BBBDDBBBBBBBBBBBBBDB..",
	"..BBBDBDBBBBDBBBBBDDBB..",
	"..BBDBBBBBBBBBBBBBBBDB..",
	"..BDBBBMBBBMBYBBBYBBBB..",
	"...RBBBMMBMMBBYBYBBBR...",
	"...RDBBMBMBMBBBYBBBBR...",
	"...RRBBMBBBMBBBYBBBRR...",
	"....RBBMBBBMBBBYBBBR....",
	".....RBBBBBBBBBBBBR.....",
	"......RRBBBDDBBBRR......",
	".......RRRRRRRRRR.......",
	"..........RRRR..........",
];

/** Width of the logo in pixels (and text columns at scale 1). */
export const SOUP_LOGO_WIDTH = 24;

/** Height of the logo in text rows at scale 1 (two pixels per row). */
export const SOUP_LOGO_ROWS = 10;

/** Theme color key backing each palette symbol. */
const PALETTE_KEYS = {
	B: "welcomeLogoBowl",
	D: "welcomeLogoSpeckle",
	R: "welcomeLogoRim",
	O: "welcomeLogoOh",
	M: "welcomeLogoMy",
	Y: "welcomeLogoMyAlt",
} as const;

type PaletteSymbol = keyof typeof PALETTE_KEYS;
type Palette = Readonly<Record<PaletteSymbol, RGB>>;

const PALETTE_SYMBOLS = Object.keys(PALETTE_KEYS) as PaletteSymbol[];

/** Half-width of the shine band along the diagonal, in normalized t units. */
const SHINE_HALF_WIDTH = 0.18;

/** Palette of the last theme asked for (a reloaded theme is a new object with a new cache id). */
let cachedPalette: { id: number; palette: Palette } | undefined;

/** Resting frames (no shine) per scale, of the last theme asked for. */
const restingFrames: Partial<Record<1 | 2, { id: number; lines: readonly string[] }>> = {};

function paletteOf(theme: Theme): Palette {
	const id = themeCacheId(theme);
	if (cachedPalette?.id === id) return cachedPalette.palette;
	const palette = {} as Record<PaletteSymbol, RGB>;
	for (const symbol of PALETTE_SYMBOLS) palette[symbol] = hexToRgb(theme.hex(PALETTE_KEYS[symbol]));
	cachedPalette = { id, palette };
	return palette;
}

function towardWhite(color: RGB, intensity: number): RGB {
	return {
		r: Math.round(color.r + (255 - color.r) * intensity),
		g: Math.round(color.g + (255 - color.g) * intensity),
		b: Math.round(color.b + (255 - color.b) * intensity),
	};
}

function shineIntensity(t: number, shine: ShineConfig | undefined): number {
	if (shine === undefined || shine.strength <= 0) return 0;
	return Math.max(0, 1 - Math.abs(t - shine.pos) / SHINE_HALF_WIDTH) * shine.strength;
}

function hexOf(color: RGB): string {
	return `#${((1 << 24) | (color.r << 16) | (color.g << 8) | color.b).toString(16).slice(1)}`;
}

function foreground(color: RGB, depth: ColorDepth): string {
	return depth === "truecolor" ? `\x1b[38;2;${color.r};${color.g};${color.b}m` : fgSgr(hexOf(color), depth);
}

function background(color: RGB, depth: ColorDepth): string {
	return depth === "truecolor" ? `\x1b[48;2;${color.r};${color.g};${color.b}m` : bgSgr(hexOf(color), depth);
}

function pixelAt(x: number, y: number, scale: number): PaletteSymbol | undefined {
	const symbol = GRID[Math.floor(y / scale)]?.[Math.floor(x / scale)];
	return symbol === undefined || symbol === "." ? undefined : (symbol as PaletteSymbol);
}

function cell(top: RGB | undefined, bottom: RGB | undefined, depth: ColorDepth): string | undefined {
	if (top !== undefined && bottom !== undefined)
		return `${foreground(top, depth)}${background(bottom, depth)}\u2580\x1b[0m`;
	if (top !== undefined) return `${foreground(top, depth)}\u2580\x1b[0m`;
	if (bottom !== undefined) return `${foreground(bottom, depth)}\u2584\x1b[0m`;
	return undefined;
}

/**
 * The logo as a grid of self-contained single-column cells: one string per
 * occupied column (escape + half-block glyph + reset) and `undefined` for
 * transparent columns, for scenes that composite cell by cell.
 */
export function soupLogoCells(
	theme: Theme,
	options?: SoupLogoOptions,
): ReadonlyArray<ReadonlyArray<string | undefined>> {
	const scale = options?.scale ?? 1;
	const shine = options?.shine;
	const depth = theme.depth;
	const palette = paletteOf(theme);
	const width = SOUP_LOGO_WIDTH * scale;
	const pixelRows = GRID.length * scale;
	const span = width + pixelRows - 1;
	const colorAt = (x: number, y: number): RGB | undefined => {
		const symbol = pixelAt(x, y, scale);
		if (symbol === undefined) return undefined;
		const intensity = shineIntensity((x + (pixelRows - 1 - y)) / span, shine);
		return intensity > 0 ? towardWhite(palette[symbol], intensity) : palette[symbol];
	};
	const rows: (string | undefined)[][] = [];
	for (let cellY = 0; cellY < pixelRows / 2; cellY++) {
		const row: (string | undefined)[] = [];
		for (let x = 0; x < width; x++) row.push(cell(colorAt(x, cellY * 2), colorAt(x, cellY * 2 + 1), depth));
		rows.push(row);
	}
	return rows;
}

/**
 * The logo as half-block rows in the theme's colors at its depth, each
 * `SOUP_LOGO_WIDTH * scale` cells wide and color-reset at its end. Frames
 * without a shine are kept per scale for the theme last asked for.
 */
export function soupLogo(theme: Theme, options?: SoupLogoOptions): readonly string[] {
	const scale = options?.scale ?? 1;
	const shine = options?.shine;
	const animated = shine !== undefined && shine.strength > 0;
	const id = themeCacheId(theme);
	const cached = restingFrames[scale];
	if (!animated && cached?.id === id) return cached.lines;
	const lines = soupLogoCells(theme, { scale, shine }).map(row => row.map(c => c ?? " ").join(""));
	if (!animated) restingFrames[scale] = { id, lines };
	return lines;
}

/** The same pixel runs as the half-block renderer, as SVG path data per palette symbol. */
const PIXEL_PATHS: Record<PaletteSymbol, string> = { B: "", D: "", R: "", O: "", M: "", Y: "" };
for (const [y, line] of GRID.entries()) {
	for (let x = 0; x < line.length;) {
		const symbol = line[x];
		if (symbol === ".") {
			x++;
			continue;
		}
		const start = x++;
		while (line[x] === symbol) x++;
		const width = x - start;
		PIXEL_PATHS[symbol as PaletteSymbol] += `M${start} ${y}h${width}v1h-${width}z`;
	}
}

/** Alt text of the logo image. */
export const SOUP_LOGO_ALT = "Oh My Soup";

let nativeLogo: { id: number; blob: string } | undefined;

/**
 * The logo as an SVG in the theme's colors, registered as a blob: the id an
 * `image` node's `blob` prop takes. A reloaded theme gets a new blob.
 */
export function soupLogoBlob(theme: Theme): string {
	const id = themeCacheId(theme);
	if (nativeLogo?.id === id) return nativeLogo.blob;
	let paths = "";
	for (const symbol of PALETTE_SYMBOLS) {
		paths += `<path fill="${theme.hex(PALETTE_KEYS[symbol])}" d="${PIXEL_PATHS[symbol]}"/>`;
	}
	const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${SOUP_LOGO_WIDTH} ${GRID.length}" shape-rendering="crispEdges">${paths}</svg>`;
	const blob = registerBlob(new TextEncoder().encode(svg), "image/svg+xml");
	nativeLogo = { id, blob };
	return blob;
}
