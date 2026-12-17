/**
 * The soup-bowl logo: theme palette defaults, the native SVG blob and the
 * terminal rows following theme changes, the welcome lockup geometry, and the
 * bowl on the setup splash.
 */
import { afterAll, describe, expect, it } from "bun:test";
import { createRoot, jsx, resolveChildren, type UiNode } from "@oh-my-soup/pi-tui";
import { getBlob } from "@oh-my-soup/pi-tui/native/blobs";
import { paintNode, staticEnvironment } from "@oh-my-soup/pi-tui/term/paint";
import { builtinThemes, loadThemeSync } from "@oh-my-soup/pi-tui/theme/loader";
import { currentTheme, setCurrentTheme } from "@oh-my-soup/pi-tui/theme/runtime";
import { SOUP_LOGO_DEFAULTS } from "@oh-my-soup/pi-tui/theme/schema";
import { createTheme, type ResolvedTheme } from "@oh-my-soup/pi-tui/theme/theme";
import { splashRows } from "../../../src/ui/styles/setup/splash";
import "../../../src/ui/styles/welcome";
import { SOUP_LOGO_ROWS, SOUP_LOGO_WIDTH, soupLogo, soupLogoBlob } from "../../../src/ui/welcome/pixel-logo";
import { type VersionUpdate, Welcome } from "../../../src/ui/welcome/welcome";

const restoreTheme = currentTheme();
afterAll(() => setCurrentTheme(restoreTheme));

/** The dark theme with its bowl color replaced. */
function recolored(bowl: string): ResolvedTheme {
	const dark = builtinThemes().dark!;
	return createTheme({ ...dark, name: "dark-recolored", colors: { ...dark.colors, welcomeLogoBowl: bowl } });
}

function svgOf(blob: string): string {
	const entry = getBlob(blob);
	if (!entry) throw new Error(`blob ${blob} is not registered`);
	return new TextDecoder().decode(entry.bytes);
}

function blobOf(node: UiNode): string {
	const props = node.props();
	return "blob" in props && typeof props.blob === "string" ? props.blob : "";
}

/** Truecolor foreground/background escapes in `rows`. */
function colorsOf(rows: readonly string[]): Set<string> {
	return new Set(rows.join("").match(/\x1b\[(?:38|48);2;\d+;\d+;\d+m/g) ?? []);
}

function findImage(node: UiNode): UiNode | undefined {
	if (node.kind === "image") return node;
	for (const child of node.children()) {
		const found = findImage(child);
		if (found) return found;
	}
	return undefined;
}

/** Paints the welcome card (no tip) at each width, ANSI stripped. */
function welcomeRows(
	theme: ResolvedTheme,
	widths: readonly number[],
	update: VersionUpdate | null = null,
): Map<number, string[]> {
	const env = staticEnvironment(theme, { reduceMotion: true });
	return createRoot(dispose => {
		const nodes = resolveChildren(
			jsx(Welcome, {
				version: () => "1.0.0",
				update: () => update,
				tip: () => undefined,
				keys: () => ({ preset: "unicode", platform: "linux" }),
				introStart: () => null,
			}),
		);
		const root = nodes()[0]!;
		const out = new Map(
			widths.map(width => [width, paintNode(env, root, width).rows.map(row => Bun.stripANSI(row))]),
		);
		dispose();
		return out;
	});
}

describe("soup logo palette", () => {
	it("gives a theme without welcome colors the soup defaults", () => {
		const theme = loadThemeSync("dark");
		for (const [key, value] of Object.entries(SOUP_LOGO_DEFAULTS)) expect(theme.hex(key)).toBe(value);
	});

	it("ships the soup theme as a built-in", () => {
		expect(builtinThemes().soup?.name).toBe("soup");
		expect(() => soupLogo(loadThemeSync("soup"))).not.toThrow();
	});

	it("rebuilds the SVG blob and the terminal rows for a recolored theme", () => {
		const before = loadThemeSync("dark");
		const after = recolored("#123456");
		const beforeSvg = svgOf(soupLogoBlob(before));
		const afterBlob = soupLogoBlob(after);
		expect(afterBlob).not.toBe(soupLogoBlob(before));
		expect(beforeSvg).toContain(`fill="${SOUP_LOGO_DEFAULTS.welcomeLogoBowl}"`);
		expect(svgOf(afterBlob)).toContain('fill="#123456"');
		expect(svgOf(afterBlob)).not.toContain(`fill="${SOUP_LOGO_DEFAULTS.welcomeLogoBowl}"`);
		expect(soupLogo(before).join("")).not.toContain("38;2;18;52;86");
		expect(soupLogo(after).join("")).toContain("38;2;18;52;86");
	});

	it("draws the bowl in the theme's color depth", () => {
		const rows = soupLogo(loadThemeSync("dark", { depth: "256" })).join("");
		expect(rows).not.toContain("38;2;");
		expect(rows).toContain("38;5;");
	});

	it("points the welcome image at the current theme's blob", () => {
		const before = loadThemeSync("dark");
		const after = recolored("#654321");
		setCurrentTheme(before);
		createRoot(dispose => {
			const card = resolveChildren(
				jsx(Welcome, {
					version: () => "1.0.0",
					update: () => null,
					tip: () => undefined,
					keys: () => ({ preset: "unicode", platform: "linux" }),
					introStart: () => null,
				}),
			)()[0]!;
			const image = findImage(card)!;
			expect(blobOf(image)).toBe(soupLogoBlob(before));
			setCurrentTheme(after);
			expect(blobOf(image)).toBe(soupLogoBlob(after));
			expect(svgOf(blobOf(image))).toContain('fill="#654321"');
			dispose();
		});
	});
});

describe("welcome lockup", () => {
	const theme = loadThemeSync("dark");
	const logo = soupLogo(theme).map(row => Bun.stripANSI(row));

	it("sets the oms wordmark and the version beside the bowl while the lockup fits, else the bowl alone", () => {
		const rows = welcomeRows(theme, [44, 43, 23]);
		// 24 bowl + 4 gap + 14 wordmark columns inside the 2-column margin.
		const fits = rows.get(44)!;
		expect(fits).toHaveLength(SOUP_LOGO_ROWS);
		expect(fits.map(row => row.slice(1, 1 + SOUP_LOGO_WIDTH))).toEqual(logo);
		const word = fits.findIndex(row => row.includes("▄▀▀▄ █▀▄▀▄ ▄▀▀"));
		const version = fits.findIndex(row => row.includes("v1.0.0"));
		expect(word).toBeGreaterThan(0);
		expect(fits[word + 1]).toContain("▀▄▄▀ █ █ █ ▄▄▀");
		expect(version).toBe(word + 3);
		expect(fits[version]!.indexOf("v1.0.0")).toBe(fits[word]!.indexOf("▄▀▀▄"));

		const narrow = rows.get(43)!;
		expect(narrow.map(row => row.trim())).toEqual(logo.map(row => row.trim()));
		expect(narrow.join("\n")).not.toContain("v1.0.0");

		expect(rows.get(23)!.join("")).toBe("");
	});

	it("trails the version with update progress without moving the lockup", () => {
		const update: VersionUpdate = { version: "1.1.0", phase: "updating", fraction: 0.5 };
		const plain = welcomeRows(theme, [80]).get(80)!;
		const updating = welcomeRows(theme, [80, 44], update);
		const wide = updating.get(80)!;
		const versionRow = wide.findIndex(row => row.includes("v1.0.0"));
		expect(wide.filter((_, index) => index !== versionRow)).toEqual(plain.filter((_, index) => index !== versionRow));
		expect(wide[versionRow]).toMatch(/v1\.0\.0 → v1\.1\.0 \S+ 50%$/);
		expect(updating.get(44)!.join("\n")).not.toContain("→");
	});
});

describe("setup splash bowl", () => {
	const theme = loadThemeSync("dark");

	it.each([
		{ width: 80, height: 40, bowlRows: SOUP_LOGO_ROWS * 2 },
		{ width: 80, height: 24, bowlRows: SOUP_LOGO_ROWS },
		{ width: 48, height: 40, bowlRows: SOUP_LOGO_ROWS },
		{ width: 23, height: 13, bowlRows: 0 },
	])("keeps the whole bowl above the skip hint at $width x $height", ({ width, height, bowlRows }) => {
		const rows = splashRows(theme, width, height, 1800).map(row => Bun.stripANSI(row));
		expect(rows).toHaveLength(height);
		const art = rows.flatMap((row, index) => (/[▀▄]/.test(row) ? [index] : []));
		expect(art).toHaveLength(bowlRows);
		const hint = rows.findIndex(row => row.includes("skip"));
		expect(hint).toBeGreaterThan(Math.max(-1, ...art));
	});

	it("sweeps a highlight over the bowl while it plays and rests after", () => {
		const bowlColors = (t: number) => colorsOf(splashRows(theme, 80, 24, t).filter(row => /[▀▄]/.test(row)));
		const resting = colorsOf([...soupLogo(theme), theme.fg("dim", "·")]);
		const playing = [...bowlColors(520)];
		expect(playing.some(color => !resting.has(color))).toBe(true);
		for (const t of [0, 5000]) for (const color of bowlColors(t)) expect(resting.has(color)).toBe(true);
	});
});
