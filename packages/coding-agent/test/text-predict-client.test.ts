import { Database } from "bun:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as path from "node:path";
import { IpcServer } from "@oh-my-soup/pi-natives";
import {
	__resetDirsFromEnvForTests,
	getAgentDir,
	getHistoryDbPath,
	getPredictStateDir,
	setAgentDir,
	TempDir,
	VERSION,
} from "@oh-my-soup/pi-utils";
import { closeTextPrediction, requestTextPrediction } from "../src/predict/client";
import { textPredictEndpoint, type TextPredictRequest, type TextPredictResponse } from "../src/predict/protocol";
import { stopServiceThread } from "../src/subprocess/service-thread";

const ENV_KEYS = ["PI_CODING_AGENT_DIR", "OMS_PROFILE", "PI_PROFILE", "HOME", "USERPROFILE", "XDG_STATE_HOME"];
let savedEnv: Record<string, string | undefined>;
let root: TempDir;
let endpoint: string;
let closePeer: (() => Promise<void>) | undefined;

beforeEach(async () => {
	closeTextPrediction();
	savedEnv = Object.fromEntries(ENV_KEYS.map(key => [key, process.env[key]]));
	root = await TempDir.create("@oms-text-predict-client-");
	process.env.HOME = root.path();
	process.env.USERPROFILE = root.path();
	delete process.env.XDG_STATE_HOME;
	setAgentDir(root.path());
	endpoint = await textPredictEndpoint(getAgentDir());
});

afterEach(async () => {
	closeTextPrediction();
	try {
		await closePeer?.();
		await stopServiceThread(endpoint);
	} finally {
		closePeer = undefined;
		for (const key of ENV_KEYS) {
			if (savedEnv[key] === undefined) delete process.env[key];
			else process.env[key] = savedEnv[key];
		}
		__resetDirsFromEnvForTests();
		await root.remove();
	}
});

/** A peer on the actual endpoint, yielding its listener when asked to upgrade. */
async function serveDaemon(version: string): Promise<string[]> {
	const received: string[] = [];
	const server = await IpcServer.listen(endpoint, { framing: "lines" }, connection => {
		connection.start(
			line => {
				const request = JSON.parse(line) as TextPredictRequest;
				received.push(request.op);
				const response: TextPredictResponse =
					request.op === "ping"
						? { id: request.id, ok: true, op: "ping", version, pid: process.pid, engines: [] }
						: request.op === "complete"
							? { id: request.id, ok: true, op: "complete", suggestion: { suffix: "ady", confidence: 0.9 } }
							: request.op === "shutdown"
								? { id: request.id, ok: true, op: "shutdown" }
								: { id: request.id, ok: false, error: `unexpected ${request.op}` };
				if (request.op === "shutdown") void closePeer?.();
				connection.send(JSON.stringify(response));
			},
			() => {},
		);
	});
	let closing: Promise<void> | undefined;
	closePeer = () => (closing ??= server.close());
	return received;
}

describe("text-predict client against a daemon from another oms version", () => {
	it("does not send a completion on a connection that arrives after the editor closes", async () => {
		const received = await serveDaemon(VERSION);
		const prediction = requestTextPrediction("ngram", "please ", "re");
		closeTextPrediction();
		await expect(prediction).rejects.toThrow();
		expect(received).not.toContain("complete");
	});

	it("uses a daemon from a newer oms instead of shutting it down", async () => {
		// After an in-place upgrade, a session still running the old build must not
		// stop the daemon every session on the new build is using.
		const [major] = VERSION.split(".");
		const received = await serveDaemon(`${Number(major) + 1}.0.0`);

		const prediction = await requestTextPrediction("ngram", "please ", "re");

		expect(prediction).toEqual({ engine: "ngram", suggestion: { suffix: "ady", confidence: 0.9 } });
		expect(received).toEqual(["ping", "complete"]);
	});

	it("replaces an older peer with a local worker and flushes its history cursor on stop", async () => {
		// Start from an existing cursor so the worker never reads the developer's foreign histories.
		const cursor = path.join(getPredictStateDir(getAgentDir(), "ngram"), "cursor.json");
		await Bun.write(cursor, JSON.stringify({ historyId: 0 }), { createPath: true });
		const db = new Database(getHistoryDbPath());
		try {
			db.run("CREATE TABLE history (id INTEGER PRIMARY KEY, prompt TEXT)");
			db.run("INSERT INTO history VALUES (1, 'please read the file')");
		} finally {
			db.close();
		}
		const received = await serveDaemon("0.0.1");

		const prediction = await requestTextPrediction("ngram", "please ", "re");
		expect(prediction.engine).toBe("ngram");
		expect(received).toContain("shutdown");
		expect(received).not.toContain("complete");
		closeTextPrediction();
		await stopServiceThread(endpoint);
		expect(await Bun.file(cursor).json()).toEqual({ historyId: 1 });
	}, 30_000);
});
