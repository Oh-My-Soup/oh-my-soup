import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "bun:test";
import { CollabController } from "@oh-my-soup/pi-coding-agent/collab/controller";
import { generateRoomKey, generateWriteToken } from "@oh-my-soup/pi-coding-agent/collab/crypto";
import { CollabHost } from "@oh-my-soup/pi-coding-agent/collab/host";
import { formatCollabLink, generateRoomId } from "@oh-my-soup/pi-coding-agent/collab/protocol";
import { resetSettingsForTest, Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { InteractiveModeContext } from "@oh-my-soup/pi-coding-agent/modes/types";
import type { JSXNode } from "@oh-my-soup/pi-tui";
import { createTestTerminal } from "@oh-my-soup/pi-tui/testing/terminal";
import { visibleWidth } from "@oh-my-soup/pi-tui/text/width";
import "../../src/ui/styles/figures";
import { currentTheme, setCurrentTheme } from "@oh-my-soup/pi-tui/theme/runtime";
import { tuiSlash } from "../helpers/codingagen-29";

type Host = NonNullable<InteractiveModeContext["collabHost"]>;

const restoreTheme = currentTheme();
/** QR modules: black on white. */
const QR_MODULES = /\x1b\[47m/;

beforeAll(async () => {
	resetSettingsForTest();
	await Settings.init({ inMemory: true });
});

afterEach(() => {
	vi.restoreAllMocks();
});

afterAll(() => {
	resetSettingsForTest();
	setCurrentTheme(restoreTheme);
});

const fakeHost = (
	options: {
		link?: string;
		viewLink?: string;
		webLink?: string | null;
		webViewLink?: string | null;
		access?: "view" | "control";
	} = {},
) =>
	({
		link: options.link ?? "relay.example.com/r/full-control",
		viewLink: options.viewLink ?? "relay.example.com/r/read-only",
		webLink: options.webLink === undefined ? "https://my.omp.sh/#full-control" : options.webLink,
		webViewLink: options.webViewLink === undefined ? "https://my.omp.sh/#read-only" : options.webViewLink,
		participants: [{ name: "host", role: "host" }],
		access: options.access ?? "control",
	}) as unknown as Host;

/** Makes every CollabHost started from now on publish `host`'s links. */
function mockStartedHostLinks(
	host = fakeHost({ webLink: "https://my.omp.sh/#started-full", webViewLink: "https://my.omp.sh/#started-view" }),
) {
	return vi.spyOn(CollabHost.prototype, "start").mockImplementation(function (this: CollabHost): Promise<void> {
		for (const key of ["link", "viewLink", "webLink", "webViewLink", "participants"] as const) {
			Object.defineProperty(this, key, { value: host[key], configurable: true });
		}
		return Promise.resolve();
	});
}

/**
 * Runs `input`, hosting `collabHost` first when given; rooms `input` starts publish `started`'s links.
 * Returns the first status, the presented block, the `start` spy and the harness for follow-up commands.
 */
async function collab(input: string, collabHost?: Host, started?: Host) {
	const h = tuiSlash({
		present: vi.fn(),
		settings: Settings.isolated({ "collab.relayUrl": "wss://relay.example.com" }),
		session: { registerSessionChangeCallback: () => () => {} },
		sessionManager: { getSessionId: () => "sess-qrcode", onPersistenceNotice: () => () => {} },
		statusLine: { setCollabStatus: () => {}, invalidate: () => {} },
		collabHost: undefined,
	});
	// `/collab` starts rooms through the controller, which builds a real CollabHost.
	h.ctx.collabController = new CollabController(h.ctx);
	if (collabHost) {
		mockStartedHostLinks(collabHost);
		await h.ctx.collabController.start({ access: collabHost.access });
	}
	const previous = h.ctx.collabController.host;
	const start = mockStartedHostLinks(started);
	expect(await h.run(input)).toBe(true);
	/** The terminal rows (with escapes) of the block `/collab` presented, at `columns`. */
	const presented = (columns: number): string[] => {
		const factory = h.present.mock.calls[0]?.[0] as (() => JSXNode) | undefined;
		if (!factory) throw new Error("/collab presented nothing");
		const term = createTestTerminal(() => ({ main: factory() }), {
			columns,
			rows: 80,
			capabilities: { hyperlinks: true },
		});
		try {
			return [...term.rows()];
		} finally {
			term.dispose();
		}
	};
	return { h, ctx: h.ctx, previous, start, status: String(h.showStatus.mock.calls[0]?.[0]), presented };
}

describe("/collab slash command QR code rendering", () => {
	it("status preserves a view-only room's published access", async () => {
		const { status } = await collab("/collab status", fakeHost({ access: "view" }));
		expect(status).toContain("my.omp.sh/#read-only");
		expect(status).not.toContain("my.omp.sh/#full-control");
	});

	it("keeps an explicit http:// browser invitation's scheme in the copied status text", async () => {
		const invitation = "http://10.66.66.8/#ws://10.66.66.8/team/relay/r/full-control";
		const { status } = await collab("/collab status", fakeHost({ webLink: invitation }));
		const shown = Bun.stripANSI(status);
		const copied = new URL(shown.slice(shown.indexOf("http://")));
		expect(copied.protocol).toBe("http:");
		expect(copied.origin).toBe("http://10.66.66.8");
		expect(copied.pathname).toBe("/");
		expect(copied.search).toBe("");
		expect(copied.hash).toBe(new URL(invitation).hash);
	});

	it.each(["control", "view"] as const)(
		"prints a complete native %s join command without browser output when no web UI is known",
		async access => {
			const relayUrl = "ws://10.66.66.8/team/relay";
			const roomId = generateRoomId();
			const key = generateRoomKey();
			const host = fakeHost({
				link: formatCollabLink(relayUrl, roomId, key, generateWriteToken()),
				viewLink: formatCollabLink(relayUrl, roomId, key),
				webLink: null,
				webViewLink: null,
				access,
			});
			const command = access === "view" ? "/collab view" : "/collab";
			const invite = access === "view" ? host.viewLink : host.link;
			const joinCommand = `oms join "${invite}"`;

			const { h, start, status } = await collab(`${command} ${relayUrl}`, undefined, host);

			expect(start).toHaveBeenCalledWith(relayUrl, "");
			expect(Bun.stripANSI(status).startsWith(joinCommand)).toBe(true);
			expect(status).not.toMatch(/browser|\x1b\]8;/i);
			if (access === "view") expect(status).not.toContain(host.link);
			expect(h.present).not.toHaveBeenCalled();
			expect(h.showError).not.toHaveBeenCalled();

			h.showStatus.mockClear();
			expect(await h.run("/collab status")).toBe(true);
			const reported = String(h.showStatus.mock.calls[0]?.[0]);
			expect(reported).toContain(joinCommand);
			expect(reported).not.toMatch(/browser|\x1b\]8;/i);
			if (access === "view") expect(reported).not.toContain(host.link);
			expect(h.present).not.toHaveBeenCalled();
		},
	);

	it("starts hosting and prints a one-shot full-control QR", async () => {
		const { status, presented } = await collab("/collab");
		expect(status).toContain("my.omp.sh/#started-full");
		expect(presented(120).join("\n")).toMatch(QR_MODULES);
	});

	it("starts hosting and prints a one-shot read-only QR", async () => {
		const { status, presented } = await collab("/collab view");
		expect(status).toContain("my.omp.sh/#started-view");
		expect(status).not.toContain("my.omp.sh/#started-full");
		const fallback = presented(10).join("\n");
		expect(fallback).toContain("https://my.omp.sh/#started-view");
		expect(fallback).not.toContain("https://my.omp.sh/#started-full");
	});

	it("prints the active full-control browser QR when hosting, with the URL on the first status row", async () => {
		// The first row survives transcript clipping.
		const webLink = `https://my.omp.sh/#${"long-collab-token".repeat(8)}`;
		const { status, presented } = await collab("/collab", fakeHost({ webLink }));
		expect(status.split("\n")[0]).toContain(webLink);
		expect(presented(120).join("\n")).toMatch(QR_MODULES);
	});

	it("prints the explicit browser UI's link and QR alongside the native command when hosting", async () => {
		const host = fakeHost({
			link: "ws://10.66.66.8/team/relay/r/full-control",
			webLink: "https://web.example/client/#ws://10.66.66.8/team/relay/r/full-control",
		});
		const { status, presented } = await collab("/collab", host);
		if (!host.webLink) throw new Error("configured browser invitation missing");
		expect(status).toContain(`oms join "${host.link}"`);
		expect(status).toContain(host.webLink);
		expect(presented(120).join("\n")).toMatch(QR_MODULES);
		// The QR encodes the browser invitation: the clipped fallback row links to it.
		expect(presented(10)[0]).toContain(host.webLink);
	});

	it("replaces a view-only room with a control room when /collab asks for control", async () => {
		const { ctx, previous, status } = await collab("/collab", fakeHost({ access: "view" }));
		expect(previous?.stopped).toBe(true);
		expect(ctx.collabHost?.access).toBe("control");
		expect(status).toContain("my.omp.sh/#started-full");
	});

	it("re-prints the view link of a view-only room for /collab view without restarting", async () => {
		const { previous, status } = await collab("/collab view", fakeHost({ access: "view" }));
		expect(previous?.stopped).toBe(false);
		expect(status).toContain("my.omp.sh/#read-only");
	});

	it("prints a one-shot read-only browser QR when hosting", async () => {
		const { status, presented } = await collab("/collab view", fakeHost());
		expect(status).toContain("https://my.omp.sh/#read-only");
		expect(status).not.toContain("https://my.omp.sh/#full-control");
		const clipped = presented(10);
		expect(clipped).toHaveLength(1);
		expect(visibleWidth(clipped[0]!)).toBeLessThanOrEqual(10);
		expect(clipped[0]).toContain("https://my.omp.sh/#read-only");
		expect(clipped[0]).not.toContain("https://my.omp.sh/#full-control");
	});
});
