import { afterAll, describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { resolveBrowserKind, resolveWebKitKind, type WebKitKind } from "@oh-my-soup/pi-coding-agent/tools/browser";
import type { BrowserParams } from "@oh-my-soup/pi-coding-agent/tools/browser/actions";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools/index";

const HOST_NAME = process.platform === "win32" ? "ABHost.exe" : "ABHost";

// Real path: the kind names the host by its real path (macOS's tmpdir is a link).
const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), "webkit-kind-")));
/** An engine directory holding an executable host. */
const engineDir = path.join(root, "engine");
const executable = path.join(engineDir, HOST_NAME);
/** An engine directory without one. */
const emptyDir = path.join(root, "empty");
await fs.mkdir(emptyDir);
await Bun.write(executable, "#!/bin/sh\n");
await fs.chmod(executable, 0o755);

afterAll(async () => {
	await fs.rm(root, { recursive: true, force: true });
});

function session(settings: Record<string, unknown> = {}): ToolSession {
	return {
		cwd: "/tmp",
		hasUI: false,
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		settings: Settings.isolated({ "browser.relay": false, ...settings }),
	};
}

const OPEN = { action: "open" } as const;
const PANE = { TERN_PANE_SOCKET: "/tmp/tern.sock", TERN_PANE: "42" };
const CMUX = { CMUX_SOCKET_PATH: "/tmp/cmux.sock" };
const CDP = { "browser.cdpUrl": "http://127.0.0.1:9333" };
const kind = (params: BrowserParams, settings: Record<string, unknown>, env: Record<string, string>) =>
	resolveBrowserKind(params, session(settings), env);
/** Env naming the engine directory with a host. */
const ENGINE = { PI_BROWSER_WEBKIT_PATH: engineDir };
/** Env naming that engine and opting in to WebKit, which is off by default (Camoufox is the managed default). */
const ENABLED = { ...ENGINE, PI_BROWSER_WEBKIT: "1" };
const EMPTY = { PI_BROWSER_WEBKIT_PATH: emptyDir };
const WEBKIT_ON = { "browser.webkit": true };

describe("resolveBrowserKind with oms's WebKit host", () => {
	it.each<[string, BrowserParams, Record<string, unknown>, Record<string, string>, string]>([
		["WebKit is not selected by default", OPEN, {}, ENGINE, "camoufox"],
		// The env override is not a fallback chain: one that holds no host hides the setting.
		[
			"an env override without a host hides the path setting",
			OPEN,
			{ ...WEBKIT_ON, "browser.webkitPath": engineDir },
			EMPTY,
			"camoufox",
		],
		["no opted-in host executable resolves", OPEN, WEBKIT_ON, EMPTY, "camoufox"],
		["browser.webkit is off", OPEN, { "browser.webkit": false }, ENGINE, "camoufox"],
		["PI_BROWSER_WEBKIT=0 overrides the setting", OPEN, WEBKIT_ON, { ...ENGINE, PI_BROWSER_WEBKIT: "0" }, "camoufox"],
		[
			"PI_BROWSER_WEBKIT=1 overrides the setting",
			OPEN,
			{ "browser.webkit": false },
			{ ...ENGINE, PI_BROWSER_WEBKIT: "1" },
			"webkit",
		],
		// `headed: false` asks for a hidden browser whatever the setting says: WebKit can be that.
		[
			"headed: false under a headed setting",
			{ ...OPEN, headed: false },
			{ ...WEBKIT_ON, "browser.headless": false },
			ENGINE,
			"webkit",
		],
		['app: "camoufox" opts out', { ...OPEN, app: "camoufox" }, WEBKIT_ON, ENGINE, "camoufox"],
		['app: "chromium" opts out', { ...OPEN, app: "chromium" }, WEBKIT_ON, ENGINE, "headless"],
		// Naming Chromium picks it outright, whatever Tern would have taken.
		['app: "chromium" beats Tern', { ...OPEN, app: "chromium" }, {}, { ...ENABLED, ...PANE }, "headless"],
		// Required: it wins over the setting that turns the backend off, over Tern, cmux and a configured CDP URL.
		[
			'app: "webkit" beats browser.webkit off',
			{ ...OPEN, app: "webkit" },
			{ "browser.webkit": false },
			ENGINE,
			"webkit",
		],
		[
			'app: "webkit" beats a headed setting',
			{ ...OPEN, app: "webkit" },
			{ "browser.headless": false },
			ENGINE,
			"webkit",
		],
		[
			'app: "webkit" beats a CDP URL, Tern and cmux',
			{ ...OPEN, app: "webkit" },
			CDP,
			{ ...ENGINE, ...PANE, ...CMUX },
			"webkit",
		],
		// Nothing an open asks for sends a required open elsewhere: a window it cannot show fails when it is shown.
		['app: "webkit" with headed: true', { ...OPEN, app: "webkit", headed: true }, {}, ENGINE, "webkit"],
		// Explicit app options, the relay, a CDP URL, Tern and cmux come first.
		["a CDP URL app", { ...OPEN, app: "http://127.0.0.1:9222" }, {}, ENABLED, "connected"],
		["an executable app", { ...OPEN, app: "/usr/bin/chromium" }, {}, ENABLED, "spawned"],
		["the relay setting", OPEN, { "browser.relay": true }, ENABLED, "relay"],
		["the CDP URL setting", OPEN, CDP, ENABLED, "connected"],
		["a Tern pane", OPEN, {}, { ...ENABLED, ...PANE }, "tern"],
		["a cmux socket", OPEN, {}, { ...ENABLED, ...CMUX }, "cmux"],
		// Opting out of Tern lands on the opted-in managed engine.
		['app: "own" under a Tern pane', { ...OPEN, app: "own" }, {}, { ...ENABLED, ...PANE }, "webkit"],
	])("%s → %p", async (_name, params, settings, env, expected) => {
		expect<string>((await kind(params, settings, env)).kind).toBe(expected);
	});

	it("uses the host found through the env override or the path setting once WebKit is selected", async () => {
		const webkit: WebKitKind = { kind: "webkit", path: executable };
		expect(await kind(OPEN, WEBKIT_ON, ENGINE)).toEqual(webkit);
		// The setting may name the executable itself.
		expect(await kind(OPEN, { ...WEBKIT_ON, "browser.webkitPath": executable }, {})).toEqual(webkit);
	});

	it("keeps a subagent on oms's WebKit host even when the parent's relay and panes are enabled", async () => {
		const child = { ...session({ "browser.relay": true }), taskDepth: 1 };
		const env = { ...ENABLED, PI_BROWSER_RELAY: "1", PI_BROWSER_TERN: "1", PI_BROWSER_CMUX: "1", ...PANE, ...CMUX };
		expect(await resolveBrowserKind(OPEN, child, env)).toEqual({ kind: "webkit", path: executable });
	});

	// Windows does not distinguish executable permission bits.
	it.skipIf(process.platform === "win32")(
		"opens Camoufox when the env override names a non-executable file",
		async () => {
			const plainFile = path.join(root, "not-executable");
			await Bun.write(plainFile, "");
			await fs.chmod(plainFile, 0o644);
			expect((await kind(OPEN, WEBKIT_ON, { PI_BROWSER_WEBKIT_PATH: plainFile })).kind).toBe("camoufox");
		},
	);

	it("runs the host a link leads to by its real path, with the viewer that ships beside it", async () => {
		const shown = path.join(root, "engine-with-viewer");
		const host = path.join(shown, HOST_NAME);
		const viewer = path.join(shown, "ABView");
		for (const file of [host, viewer]) {
			await Bun.write(file, "#!/bin/sh\n");
			await fs.chmod(file, 0o755);
		}
		// Tern links the engine directory to a version; run the resolved host and its own helpers.
		const link = path.join(root, "engine-link");
		await fs.symlink(shown, link, "junction");
		const env = { PI_BROWSER_WEBKIT: "1", PI_BROWSER_WEBKIT_PATH: link };
		const webkit: WebKitKind = { kind: "webkit", path: host, viewer };
		expect(await kind({ ...OPEN, headed: true }, {}, env)).toEqual(webkit);
		expect(await kind(OPEN, { "browser.headless": false }, env)).toEqual(webkit);
		expect(await kind({ ...OPEN, headed: true, app: "webkit" }, {}, env)).toEqual(webkit);
	});

	it("leaves a visible window to Camoufox on an engine without a viewer", async () => {
		const headed = { kind: "camoufox", headless: false };
		expect(await kind({ ...OPEN, headed: true }, {}, ENABLED)).toMatchObject(headed);
		expect(await kind(OPEN, { "browser.headless": false }, ENABLED)).toMatchObject(headed);
	});

	it('fails a required app: "webkit" when the host is unavailable, never a quiet fallback', async () => {
		const required = { ...OPEN, app: "webkit" } as const;
		for (const env of [EMPTY, { ...ENGINE, PI_BROWSER_WEBKIT: "0" }]) {
			await expect(kind(required, {}, env)).rejects.toThrow(/app: "webkit" requires oms's WebKit engine/);
		}
	});

	it("looks for the platform's executable name in an engine directory and takes a file path as given", async () => {
		const windowsEngine = path.join(root, "windows-engine");
		const windowsHost = path.join(windowsEngine, "ABHost.exe");
		await Bun.write(windowsHost, "");
		await fs.chmod(windowsHost, 0o755);
		const inDirectory = { PI_BROWSER_WEBKIT_PATH: windowsEngine };
		expect(resolveWebKitKind(null, inDirectory, "win32")).toEqual({ kind: "webkit", path: windowsHost });
		// The same directory holds no host for another platform.
		expect(resolveWebKitKind(null, inDirectory, "linux")).toBeNull();
		// A file is the executable whatever it is called and whatever the platform.
		for (const [file, platform] of [
			[windowsHost, "linux"],
			[executable, "win32"],
		] as const) {
			expect(resolveWebKitKind(null, { PI_BROWSER_WEBKIT_PATH: file }, platform)).toEqual({
				kind: "webkit",
				path: file,
			});
		}
	});
});
