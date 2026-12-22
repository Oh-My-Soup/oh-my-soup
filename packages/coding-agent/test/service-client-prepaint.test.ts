import { afterEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import {
	ownStartupFrame,
	stopPendingStartupComposer,
	takeStartupComposerLease,
} from "@oh-my-soup/pi-coding-agent/modes/startup-frame";
import { tryAttachService } from "@oh-my-soup/pi-coding-agent/service/client";
import { servicePaths } from "@oh-my-soup/pi-coding-agent/service/paths";
import { getAgentDir, setAgentDir } from "@oh-my-soup/pi-utils/dirs";
import type { AppFrame } from "../src/modes/interactive/frame";

function fakeFrame(stop: () => Promise<void>): AppFrame {
	return { shell: { stop } } as unknown as AppFrame;
}

describe("startup composer hand-back before service attach", () => {
	const tempDirs: string[] = [];
	const originalAgentDir = getAgentDir();
	let server: net.Server | undefined;

	afterEach(async () => {
		await stopPendingStartupComposer();
		if (server) {
			const closing = server;
			server = undefined;
			await new Promise<void>(resolve => closing.close(() => resolve()));
		}
		setAgentDir(originalAgentDir);
		for (const dir of tempDirs.splice(0)) {
			await fs.rm(dir, { recursive: true, force: true });
		}
	});

	it("stopPendingStartupComposer waits for shell.stop() before resolving", async () => {
		const gate = Promise.withResolvers<void>();
		let releasedKeys = false;
		let stopFinished = false;
		ownStartupFrame(() => ({
			frame: fakeFrame(async () => {
				await gate.promise;
				stopFinished = true;
			}),
			started: Promise.resolve(),
			cwd: process.cwd(),
			cache: undefined,
			releaseKeys: () => {
				releasedKeys = true;
			},
		}));

		const stopping = stopPendingStartupComposer();
		expect(releasedKeys).toBe(true);
		await Bun.sleep(10);
		expect(stopFinished).toBe(false);

		gate.resolve();
		await stopping;
		expect(stopFinished).toBe(true);
	});

	it("ComposerLease.dispose waits for shell.stop() before resolving", async () => {
		const gate = Promise.withResolvers<void>();
		let stopFinished = false;
		ownStartupFrame(() => ({
			frame: fakeFrame(async () => {
				await gate.promise;
				stopFinished = true;
			}),
			started: Promise.resolve(),
			cwd: process.cwd(),
			cache: undefined,
			releaseKeys: () => {},
		}));

		const lease = takeStartupComposerLease();
		expect(lease).toBeDefined();
		const disposing = lease!.dispose();
		await Bun.sleep(10);
		expect(stopFinished).toBe(false);

		gate.resolve();
		await disposing;
		expect(stopFinished).toBe(true);
	});

	it.skipIf(process.platform === "win32")(
		"tryAttachService waits for stopPendingStartupComposer before sending attach handshake",
		async () => {
			const dir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-client-prepaint-"));
			tempDirs.push(dir);
			setAgentDir(dir);
			const paths = servicePaths();
			await fs.mkdir(paths.dir, { recursive: true, mode: 0o700 });
			await fs.writeFile(paths.token, "a".repeat(64), { mode: 0o600 });

			const events: string[] = [];
			const stopGate = Promise.withResolvers<void>();
			const connected = Promise.withResolvers<void>();

			server = net.createServer(socket => {
				connected.resolve();
				socket.on("data", () => {
					events.push("server-received-frame");
					// Close immediately so tryAttachService settles without needing a TTY.
					socket.destroy();
				});
			});
			await new Promise<void>((resolve, reject) => {
				server!.once("error", reject);
				server!.listen(paths.endpoint, () => resolve());
			});

			ownStartupFrame(() => ({
				frame: fakeFrame(async () => {
					events.push("stop-started");
					await stopGate.promise;
					events.push("stop-finished");
				}),
				started: Promise.resolve(),
				cwd: dir,
				cache: undefined,
				releaseKeys: () => {
					events.push("keys-released");
				},
			}));

			const attaching = tryAttachService(dir).catch(() => false);
			await connected.promise;
			await Bun.sleep(20);
			// The service must not receive SERVICE_HELLO (nor relay take raw mode / stdout)
			// while the prepaint composer's async hand-back is still pending.
			expect(events).toEqual(["keys-released", "stop-started"]);

			stopGate.resolve();
			await attaching;
			expect(events).toEqual(["keys-released", "stop-started", "stop-finished", "server-received-frame"]);
		},
	);
});
