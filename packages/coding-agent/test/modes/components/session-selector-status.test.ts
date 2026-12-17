import { afterAll, describe, expect, it } from "bun:test";
import { loadThemeSync } from "@oh-my-soup/pi-tui/theme/loader";
import { currentTheme, setCurrentTheme } from "@oh-my-soup/pi-tui/theme/runtime";
import { mountSessionSelector, sessionEntry } from "../../helpers/session-selector";

const restoreTheme = currentTheme();
afterAll(() => setCurrentTheme(restoreTheme));

describe("session selector status badges", () => {
	it("marks a service-owned session as in progress rather than done or interrupted", () => {
		const picker = mountSessionSelector({
			sessions: [sessionEntry("live", "Live session", "2024-01-02T00:00:00Z", { status: "running" })],
		});
		try {
			const row = picker
				.screen()
				.split("\n")
				.find(line => line.includes("Live session"));
			// The overlay terminal paints with the dark theme.
			const pending = loadThemeSync("dark").symbols.symbol("status.pending");
			expect(row).toContain(`${pending} in progress`);
			expect(row).not.toMatch(/done|interrupted/);
		} finally {
			picker.term.dispose();
		}
	});
});
