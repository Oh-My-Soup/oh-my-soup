import { expect, test } from "bun:test";
import { getTtsLocalModelSpec, resolveTtsSpeed, ttsDurationDelta } from "../../src/tts/models";

test.each([
	[1.3, 1.3],
	[0.1, 0.5],
	[0, 0.5],
	[-2, 0.5],
	[9, 2.5],
	[undefined, 1],
	[Number.NaN, 1],
	[Number.POSITIVE_INFINITY, 1],
])("resolveTtsSpeed(%p) clamps to the band, defaulting to 1 → %p", (rate, speed) => {
	expect(resolveTtsSpeed(rate)).toBe(speed);
});

test("maps speed onto Phonon's duration_delta curve, clamped to its endpoints", () => {
	const spec = getTtsLocalModelSpec("phonon-31m");
	if (spec?.engine !== "phonon") throw new Error("phonon-31m is not a Phonon model");
	expect([0.5, 2, 1].map(speed => ttsDurationDelta(spec, speed))).toEqual([0.5, -0.5, 0]);
	expect(ttsDurationDelta(spec, 1.04)).toBeCloseTo(-0.05, 10);
});
