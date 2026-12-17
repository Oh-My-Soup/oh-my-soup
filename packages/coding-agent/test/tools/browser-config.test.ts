import { describe, expect, it } from "bun:test";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { resolveBrowserKind } from "@oh-my-soup/pi-coding-agent/tools/browser";

function sessionWith(settings: Record<string, unknown>): ToolSession {
	return {
		cwd: process.cwd(),
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		settings: Settings.isolated(settings),
	};
}

describe("browser backend precedence", () => {
	it("opens Camoufox without an app or configured browser", async () => {
		expect(await resolveBrowserKind({ action: "open" }, sessionWith({}), {})).toMatchObject({
			kind: "camoufox",
			headless: true,
		});
	});

	it("honors an explicit Camoufox open over relay and CDP defaults", async () => {
		const session = sessionWith({ "browser.relay": true, "browser.cdpUrl": "http://127.0.0.1:9222" });
		expect(await resolveBrowserKind({ action: "open", app: "camoufox", headed: true }, session, {})).toMatchObject({
			kind: "camoufox",
			headless: false,
		});
	});

	it("skips the relay on auto and opens Camoufox when there is nothing to attach to", async () => {
		const session = sessionWith({ "browser.relay": true });
		expect((await resolveBrowserKind({ action: "open", app: "auto" }, session, {})).kind).toBe("camoufox");
	});

	it("uses configured CDP before cmux or Camoufox while preserving an explicit endpoint override", async () => {
		const session = sessionWith({
			"browser.cdpUrl": " http://127.0.0.1:9222/ ",
			"browser.relay": false,
			"browser.cmux": true,
		});
		const env = { CMUX_SOCKET_PATH: "/tmp/cmux.sock" };
		expect(await resolveBrowserKind({ action: "open" }, session, env)).toEqual({
			kind: "connected",
			cdpUrl: "http://127.0.0.1:9222",
		});
		expect(await resolveBrowserKind({ action: "open", app: "http://127.0.0.1:9333/" }, session, env)).toEqual({
			kind: "connected",
			cdpUrl: "http://127.0.0.1:9333",
		});
	});
});
