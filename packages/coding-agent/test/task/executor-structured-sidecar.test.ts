/**
 * Regression coverage for the `<id>.json` structured-output sidecar
 * lifecycle: a replacement write failure must not leave a stale sidecar from
 * an earlier turn answering `agent://<id>/<field>` with superseded data, and
 * a schema-invalid yield with parsed data must still get a sidecar so its
 * full payload stays recoverable via `agent://<id>` (PR #10625 review).
 */
import { afterEach, describe, expect, it, vi } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import type { AgentSession } from "@oh-my-soup/pi-coding-agent/session/agent-session";
import { runSubprocess } from "@oh-my-soup/pi-coding-agent/task/executor";
import { AgentProtocolHandler } from "@oh-my-soup/pi-coding-agent/internal-urls/agent-protocol";
import { parseInternalUrl } from "@oh-my-soup/pi-coding-agent/internal-urls/parse";
import {
	registerArtifactsDir,
	resetRegisteredArtifactDirsForTests,
} from "@oh-my-soup/pi-coding-agent/internal-urls/registry-helpers";
import { AgentRegistry } from "@oh-my-soup/pi-coding-agent/registry/agent-registry";
import * as sdkModule from "@oh-my-soup/pi-coding-agent/sdk";
import { formatTaskResultSummary } from "@oh-my-soup/pi-coding-agent/task/result-summary";
import { NotesTool } from "@oh-my-soup/pi-coding-agent/tools/notes";
import { EventBus } from "@oh-my-soup/pi-coding-agent/utils/event-bus";
import type { LoadExtensionsResult } from "@oh-my-soup/pi-coding-agent/extensibility/extensions/types";
import {
	childSessionDefaults,
	executorOptions,
	mockCreateAgentSession,
	sessionEvents,
	yieldEnd,
} from "../helpers/Ucodingagen10";

const schema = { type: "object", properties: { ok: { type: "boolean" } }, required: ["ok"] };

function yieldPayload(id: string, artifactsDir: string, data: unknown) {
	const { emit, subscribe } = sessionEvents();
	mockCreateAgentSession({
		...childSessionDefaults(),
		subscribe,
		prompt: async () => {
			emit(yieldEnd(data));
			return true;
		},
	} as unknown as AgentSession);
	return executorOptions(id, { artifactsDir, outputSchema: schema, settings: Settings.isolated() });
}

describe("structured output sidecar lifecycle", () => {
	let artifactsDir: string | undefined;

	afterEach(async () => {
		vi.restoreAllMocks();
		AgentRegistry.resetGlobalForTests();
		resetRegisteredArtifactDirsForTests();
		if (artifactsDir) await fs.rm(artifactsDir, { recursive: true, force: true });
		artifactsDir = undefined;
	});

	it("delivers a recoverable notes link after child disposal without changing the schema payload", async () => {
		artifactsDir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-notes-completion-"));
		registerArtifactsDir(artifactsDir);
		const data = { notes: "schema result, not saved session notes" };
		vi.spyOn(sdkModule, "createAgentSession").mockImplementation(async options => {
			const manager = options?.sessionManager;
			if (!manager) throw new Error("Missing child session manager");
			const notes = new NotesTool({
				cwd: manager.getCwd(),
				hasUI: false,
				getSessionFile: () => manager.getSessionFile() ?? null,
				getSessionSpawns: () => "*",
				sessionManager: manager,
				settings: Settings.isolated(),
			});
			const { emit, subscribe } = sessionEvents();
			const session = {
				...childSessionDefaults(),
				sessionManager: manager,
				dispose: async () => manager.close(),
				subscribe,
				prompt: async () => {
					await notes.execute("save", { op: "set", key: "recovery", text: "address 0x402000; retained evidence" });
					emit(yieldEnd(data, "yield-notes"));
					return true;
				},
			} as unknown as AgentSession;
			return {
				session,
				extensionsResult: { extensions: [], errors: [] } as unknown as LoadExtensionsResult,
				setToolUIContext: () => {},
				eventBus: new EventBus(),
			};
		});
		const result = await runSubprocess(
			executorOptions("NotesWorker", {
				cwd: artifactsDir,
				task: "save findings",
				settings: Settings.isolated(),
				keepAlive: false,
				artifactsDir,
				outputSchema: { type: "object", properties: { notes: { type: "string" } }, required: ["notes"] },
			}),
		);
		const summary = formatTaskResultSummary(result, { totalDurationMs: result.durationMs });
		const uri = /<notes href="([^"]+)"/.exec(summary)?.[1];
		if (!uri) throw new Error("Completion did not expose saved notes");
		AgentRegistry.resetGlobalForTests();
		const handler = new AgentProtocolHandler();
		const recovered = await handler.resolve(parseInternalUrl(uri), {
			settings: Settings.isolated({ "notes.timestamps": false }),
		});
		expect(JSON.parse(recovered.content)).toEqual([{ key: "recovery", text: "address 0x402000; retained evidence" }]);
		expect((await handler.resolve(parseInternalUrl("agent://NotesWorker/notes"))).content).toBe(data.notes);
	});

	it("drops a stale sidecar instead of leaving it behind when the replacement write fails", async () => {
		artifactsDir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-sidecar-test-"));
		const id = "SidecarProbe";
		const sidecarPath = path.join(artifactsDir, `${id}.json`);
		await fs.writeFile(sidecarPath, JSON.stringify({ summary: "stale from an earlier turn" }));

		const options = yieldPayload(id, artifactsDir, { ok: true });

		const originalWrite = Bun.write.bind(Bun);
		vi.spyOn(Bun, "write").mockImplementation(((dest: unknown, ...rest: unknown[]) => {
			if (typeof dest === "string" && dest.includes(`${id}.json.tmp-`)) {
				return Promise.reject(new Error("simulated disk failure"));
			}
			return (originalWrite as (...args: unknown[]) => unknown)(dest, ...rest);
		}) as typeof Bun.write);

		const result = await runSubprocess(options);

		expect(result.exitCode).toBe(0);
		expect(result.structuredOutput).toMatchObject({ status: "valid", data: { ok: true } });
		// The <id>.md artifact republished successfully...
		expect(result.outputPath).toBe(path.join(artifactsDir, `${id}.md`));
		// ...but the sidecar write failed, so the stale sidecar must not survive
		// to keep answering agent://<id>/<field> with the superseded payload.
		await expect(fs.stat(sidecarPath)).rejects.toThrow();
	});

	it("removes a stale sidecar instead of leaving it when the serialized data is undefined", async () => {
		// Regression: `Object.hasOwn(structured, "data")` can be true while
		// `JSON.stringify(structured.data, null, 2)` itself returns
		// `undefined` (e.g. `structured.data === undefined`) — previously
		// neither a write nor a removal happened, leaving a stale sidecar
		// from an earlier turn behind (PR #10625 review).
		artifactsDir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-sidecar-test-"));
		const id = "UndefinedDataProbe";
		const sidecarPath = path.join(artifactsDir, `${id}.json`);
		await fs.writeFile(sidecarPath, JSON.stringify({ summary: "stale from an earlier turn" }));

		const options = yieldPayload(id, artifactsDir, { ok: true });

		const originalStringify = JSON.stringify.bind(JSON);
		vi.spyOn(JSON, "stringify").mockImplementation(((value: unknown, ...rest: unknown[]) => {
			// Narrowly target only the yielded `{ ok: true }` payload so other
			// concurrent JSON.stringify calls in the pipeline are unaffected.
			if (
				value !== null &&
				typeof value === "object" &&
				!Array.isArray(value) &&
				Object.keys(value).length === 1 &&
				"ok" in value &&
				value.ok === true
			) {
				return undefined as unknown as string;
			}
			return (originalStringify as (...args: unknown[]) => unknown)(value, ...rest) as string;
		}) as typeof JSON.stringify);

		const result = await runSubprocess(options);

		expect(result.structuredOutput?.data).toEqual({ ok: true });
		await expect(fs.stat(sidecarPath)).rejects.toThrow();
	});

	it("persists the sidecar for a schema-invalid yield that still carries parsed data", async () => {
		// Regression: previously the sidecar was written only for
		// `status === "valid"`, so an oversized invalid payload had no
		// recovery path beyond the truncated inline preview.
		artifactsDir = await fs.mkdtemp(path.join(os.tmpdir(), "oms-sidecar-test-"));
		const id = "InvalidSidecarProbe";

		// `ok` is a string, not a boolean — violates the schema below, but the
		// data still parses and must be preserved.
		const options = yieldPayload(id, artifactsDir, { ok: "not-a-boolean" });

		const result = await runSubprocess(options);

		expect(result.structuredOutput?.status).toBe("invalid");
		const sidecarPath = path.join(artifactsDir, `${id}.json`);
		const sidecar = JSON.parse(await fs.readFile(sidecarPath, "utf-8"));
		expect(sidecar).toEqual({ ok: "not-a-boolean" });
	});
});
