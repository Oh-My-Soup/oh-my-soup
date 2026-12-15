import { describe, expect, it } from "bun:test";
import {
	encodeTextSized,
	getHangulCompatibilityJamoWidth,
	setHangulCompatibilityJamoWidth,
	sliceWithWidth,
	visibleWidth,
	wrapLiteralLine,
	wrapTextWithAnsi,
} from "@oh-my-soup/pi-tui/utils";

describe("wrapLiteralLine", () => {
	function slicedRows(line: string, width: number): string[] {
		const columns = Math.max(1, width);
		const total = visibleWidth(line);
		if (total === 0) return [""];
		const rows: string[] = [];
		for (let start = 0; start < total;) {
			let part = sliceWithWidth(line, start, columns, true);
			if (!part.width) part = sliceWithWidth(line, start, columns);
			rows.push(part.text);
			start += Math.max(1, part.width);
		}
		return rows;
	}

	it("retains whitespace and oversized graphemes without word wrapping", () => {
		expect(wrapLiteralLine("a bc  ", 3)).toEqual(["a b", "c  "]);
		expect(wrapLiteralLine("a\t界e\u0301 ", 1)).toEqual(["a", "\t", "界", "e\u0301", " "]);
		expect(wrapLiteralLine("\x1b[31m\x1b[0m", 2)).toEqual([""]);
		expect(wrapLiteralLine("", 0)).toEqual([""]);
	});

	it("matches strict slices and oversized fallback at each column boundary", () => {
		for (const line of [
			"\u200ba\u200b界\u200b\tb",
			"👩‍💻⚠️e\u0301\ud800x\udc00",
			"\x1b[31mabc界d\x1b[0m\x1b[4mef\x1b[24m",
			"\x1b]8;;https://example.org\x07link\x1b]8;;\x07  tail",
			"\x1b[1ma\u200b\x1b[22m界\tb\x1b",
			`a${encodeTextSized("界ab", { scale: 2 })}b`,
			`\x1b[31m${encodeTextSized("a界b", { widthCells: 7 })}\x1b[0mcd`,
			`${encodeTextSized("abc", { scale: 3 })}${encodeTextSized("👩‍💻x", { scale: 2 })}z`,
		]) {
			for (const width of [0, 1, 2, 3, 5, 8, 16]) {
				expect(wrapLiteralLine(line, width)).toEqual(slicedRows(line, width));
			}
		}
	});

	it("uses the active compatibility jamo width", () => {
		const previous = getHangulCompatibilityJamoWidth();
		try {
			for (const mode of [1, 2, "unicode"] as const) {
				setHangulCompatibilityJamoWidth(mode);
				const line = "ㄱaㄴ\u3164ㄷ";
				expect(wrapLiteralLine(line, 2)).toEqual(slicedRows(line, 2));
			}
		} finally {
			setHangulCompatibilityJamoWidth(previous);
		}
	});

	it("reflows a long terminal row without losing a boundary", () => {
		const row = "0123456789".repeat(10);
		expect(wrapLiteralLine(row.repeat(1000), 100)).toEqual(Array(1000).fill(row));
	});
});

describe("wrapTextWithAnsi", () => {
	describe("underline styling", () => {
		it("should not apply underline style before the styled text", () => {
			const underlineOn = "\x1b[4m";
			const underlineOff = "\x1b[24m";
			const url = "https://example.com/very/long/path/that/will/wrap";
			const text = `read this thread ${underlineOn}${url}${underlineOff}`;

			const wrapped = wrapTextWithAnsi(text, 40);

			// First line should NOT contain underline code - it's just "read this thread"
			expect(wrapped[0]).toBe("read this thread");

			// Second line should start with underline, have URL content
			expect(wrapped[1].startsWith(underlineOn)).toStrictEqual(true);
			expect(wrapped[1].includes("https://")).toBe(true);
		});

		it("should not have whitespace before underline reset code", () => {
			const underlineOn = "\x1b[4m";
			const underlineOff = "\x1b[24m";
			const textWithUnderlinedTrailingSpace = `${underlineOn}underlined text here ${underlineOff}more`;

			const wrapped = wrapTextWithAnsi(textWithUnderlinedTrailingSpace, 18);

			expect(wrapped[0].includes(` ${underlineOff}`)).toBe(false);
		});

		it("should not bleed underline to padding - each line should end with reset for underline only", () => {
			const underlineOn = "\x1b[4m";
			const underlineOff = "\x1b[24m";
			const url = "https://example.com/very/long/path/that/will/definitely/wrap";
			const text = `prefix ${underlineOn}${url}${underlineOff} suffix`;

			const wrapped = wrapTextWithAnsi(text, 30);

			// Middle lines (with underlined content) should end with underline-off, not full reset
			// Line 1 and 2 contain underlined URL parts
			for (let i = 1; i < wrapped.length - 1; i++) {
				const line = wrapped[i];
				if (line.includes(underlineOn)) {
					// Should end with underline off, NOT full reset
					expect(line.endsWith(underlineOff)).toBe(true);
					expect(line.endsWith("\x1b[0m")).toBe(false);
				}
			}
		});
	});

	describe("background color preservation", () => {
		it("should preserve background color across wrapped lines without full reset", () => {
			const bgBlue = "\x1b[44m";
			const reset = "\x1b[0m";
			const text = `${bgBlue}hello world this is blue background text${reset}`;

			const wrapped = wrapTextWithAnsi(text, 15);

			// Each line should have background color
			for (const line of wrapped) {
				expect(line.includes(bgBlue)).toBe(true);
			}

			// Middle lines should NOT end with full reset (kills background for padding)
			for (let i = 0; i < wrapped.length - 1; i++) {
				expect(wrapped[i].endsWith("\x1b[0m")).toBe(false);
			}
		});

		it("should reset underline but preserve background when wrapping underlined text inside background", () => {
			const underlineOn = "\x1b[4m";
			const underlineOff = "\x1b[24m";
			const reset = "\x1b[0m";

			const text = `\x1b[41mprefix ${underlineOn}UNDERLINED_CONTENT_THAT_WRAPS${underlineOff} suffix${reset}`;

			const wrapped = wrapTextWithAnsi(text, 20);

			// All lines should have background color 41 (either as \x1b[41m or combined like \x1b[4;41m)
			for (const line of wrapped) {
				const hasBgColor = line.includes("[41m") || line.includes(";41m") || line.includes("[41;");
				expect(hasBgColor).toBe(true);
			}

			// Lines with underlined content should use underline-off at end, not full reset
			for (let i = 0; i < wrapped.length - 1; i++) {
				const line = wrapped[i];
				// If this line has underline on, it should end with underline off (not full reset)
				if (
					(line.includes("[4m") || line.includes("[4;") || line.includes(";4m")) &&
					!line.includes(underlineOff)
				) {
					expect(line.endsWith(underlineOff)).toBe(true);
					expect(line.endsWith("\x1b[0m")).toBe(false);
				}
			}
		});
	});

	describe("strikethrough styling", () => {
		it("disables strikethrough at wrapped line ends while preserving fg/bg colors", () => {
			const strikeOn = "\x1b[9m";
			const strikeOff = "\x1b[29m";
			const fgRed = "\x1b[38;5;196m";
			const bgGray = "\x1b[48;5;236m";
			const reset = "\x1b[0m";
			const text = `${fgRed}${bgGray}${strikeOn}strikethrough content that wraps across lines${strikeOff}${reset}`;

			const wrapped = wrapTextWithAnsi(text, 16);
			expect(wrapped.length).toBeGreaterThan(1);

			for (let i = 0; i < wrapped.length - 1; i++) {
				const line = wrapped[i];
				if (line.includes(strikeOn) || line.includes(";9") || line.includes("[9;")) {
					expect(line.endsWith(strikeOff)).toBe(true);
					expect(line.endsWith("\x1b[0m")).toBe(false);
				}
			}

			for (let i = 1; i < wrapped.length; i++) {
				const line = wrapped[i];
				expect(line.includes("38;5;196")).toBe(true);
				expect(line.includes("48;5;236")).toBe(true);
			}
		});
	});
	describe("basic wrapping", () => {
		it("should wrap plain text correctly", () => {
			const text = "hello world this is a test";
			const wrapped = wrapTextWithAnsi(text, 10);

			expect(wrapped.length > 1).toBe(true);
			for (const line of wrapped) {
				expect(visibleWidth(line) <= 10).toBe(true);
			}
		});

		it("should truncate trailing whitespace that exceeds width", () => {
			const twoSpacesWrappedToWidth1 = wrapTextWithAnsi("  ", 1);
			expect(visibleWidth(twoSpacesWrappedToWidth1[0]) <= 1).toBe(true);
		});

		it("should preserve color codes across wraps", () => {
			const red = "\x1b[31m";
			const reset = "\x1b[0m";
			const text = `${red}hello world this is red${reset}`;

			const wrapped = wrapTextWithAnsi(text, 10);

			// Each continuation line should start with red code
			for (let i = 1; i < wrapped.length; i++) {
				expect(wrapped[i].startsWith(red)).toBe(true);
			}

			// Middle lines should not end with full reset
			for (let i = 0; i < wrapped.length - 1; i++) {
				expect(wrapped[i].endsWith("\x1b[0m")).toBe(false);
			}
		});
	});
});
