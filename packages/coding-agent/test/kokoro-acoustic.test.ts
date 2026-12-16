import { describe, expect, test } from "bun:test";
import { predictDurations } from "../src/tts/kokoro-acoustic";

describe("Kokoro duration alignment", () => {
	test("keeps silent boundary tokens and rounds half-frame durations to even", () => {
		const logits = new Float32Array(4 * 50).fill(-100);
		// Each zero logit contributes half a frame: the two interior tokens predict 2.5 and 3.5.
		logits.fill(0, 50, 55);
		logits.fill(0, 100, 107);
		expect([...predictDurations(logits, 1)]).toEqual([0, 1, 3, 7, 8]);
	});

	test("scales the sum of all 50 sigmoid bins before rounding each token independently", () => {
		const logits = new Float32Array(2 * 50);
		logits.fill(100, 0, 50);
		// 50 / 2 and 25 / 2 -> 25 and 12, not 25 and 13.
		expect([...predictDurations(logits, 2)]).toEqual([0, 25, 37]);
		expect([...predictDurations(logits, 0.5)]).toEqual([0, 100, 150]);
	});
});
