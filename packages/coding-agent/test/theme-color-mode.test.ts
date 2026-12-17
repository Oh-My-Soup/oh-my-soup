import { describe, expect, it } from "bun:test";
import { capabilitiesFromEnv } from "@oh-my-soup/pi-tui/driver/caps/env";
import { detectTerminalId } from "@oh-my-soup/pi-tui/driver/caps/identity";
import { depthOf, fgSgr } from "@oh-my-soup/pi-tui/theme/color";

describe("theme color mode", () => {
	it("emits 256-color SGR for macOS Terminal.app", () => {
		const env = { TERM_PROGRAM: "Apple_Terminal", TERM: "xterm-256color" };
		const depth = depthOf(
			capabilitiesFromEnv(env, {
				id: detectTerminalId(env),
				platform: "darwin",
				wsl: false,
				tmuxPassthrough: false,
			}),
		);

		expect(depth).toBe("256");
		expect(fgSgr("#f5e0ac", depth)).toBe("\x1b[38;5;223m");
	});
});
