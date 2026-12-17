import { describe, expect, it } from "bun:test";
import { cfgToolsFormat } from "../src/session/context-settings";

describe("tools.format", () => {
	it("defaults to model-compatible automatic selection", () => {
		expect(cfgToolsFormat.default).toBe("auto");
		expect(cfgToolsFormat.enumValues).toContain("emoji");
	});
});
