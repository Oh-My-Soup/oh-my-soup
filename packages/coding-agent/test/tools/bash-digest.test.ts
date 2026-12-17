import { afterEach, beforeEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { type AgentToolContext, type AgentToolResult, validateAgentToolArguments } from "@oh-my-soup/pi-agent-core";
import type { ToolResultMessage } from "@oh-my-soup/pi-ai";
import { AsyncJobManager } from "@oh-my-soup/pi-coding-agent/async";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { releaseShellSessions } from "@oh-my-soup/pi-coding-agent/exec/bash-executor";
import { ArtifactManager } from "@oh-my-soup/pi-coding-agent/session/artifacts";
import { BUILTIN_TOOLS, type ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { BashTool, type BashToolInput } from "@oh-my-soup/pi-coding-agent/tools/bash";
import { readDigestArtifact } from "@oh-my-soup/pi-coding-agent/tools/insight/digest-artifacts";
import { resolveToolEnvironment } from "@oh-my-soup/pi-coding-agent/tools/insight/environment";
import { spillUrl, TempDir } from "@oh-my-soup/pi-utils";

const line = "src/example.ts:12:3 error TS2304: Cannot find name 'missing'.\n";
const command = "bun emit.js";
let dir: TempDir;
let session: ToolSession;
let jobs: AsyncJobManager;
let artifacts: ArtifactManager;
let messages: ToolResultMessage[];

beforeEach(async () => {
	dir = await TempDir.create("@bash-digest-");
	artifacts = new ArtifactManager(dir.join("artifacts"), null);
	jobs = new AsyncJobManager({});
	messages = [];
	session = {
		cwd: dir.absolute(),
		hasUI: false,
		timedPromotion: false,
		settings: Settings.isolated({
			"bashInterceptor.enabled": false,
			"shellMinimizer.enabled": true,
		}),
		getSessionId: () => dir.absolute(),
		getAgentId: () => "Worker",
		getSessionFile: () => null,
		getSessionSpawns: () => null,
		getEnabledToolNames: () => ["bash", "environment", "digest"],
		getContextMessages: () => messages,
		getArtifactManager: () => artifacts,
		allocateOutputArtifact: () => artifacts.allocatePath(),
		asyncJobManager: jobs,
	};
});

/** Spill files under a manager's `local://` root; none before the first spill. */
async function spillFiles(manager: ArtifactManager): Promise<string[]> {
	try {
		return await fs.readdir(manager.dir);
	} catch {
		return [];
	}
}

afterEach(async () => {
	await jobs.dispose();
	releaseShellSessions(dir.absolute());
	await dir[Symbol.asyncDispose]();
});

async function emit(count: number, status = 0) {
	await Bun.write(
		dir.join("emit.js"),
		`process.stdout.write(${JSON.stringify(line)}.repeat(${count})); process.exitCode = ${status};`,
	);
}

/** `background` promotes the run to a job at once, as an incoming message does. */
function call(id: string, input: BashToolInput = { command }, background = false) {
	const steering = new AbortController();
	if (background) steering.abort();
	const context = {
		toolCall: {
			batchId: id,
			total: 1,
			index: 0,
			toolCalls: [{ name: "bash", id }],
			steeringSignal: steering.signal,
		},
	} as AgentToolContext;
	return new BashTool(session).execute(id, input, undefined, undefined, context);
}

function text(result: AgentToolResult): string {
	return result.content.find(block => block.type === "text")!.text;
}

describe("bash model output", () => {
	it("keeps exit status and a replayable original; compares only a visible, intact baseline", async () => {
		await emit(100, 3);
		const first = await call("one");
		const meta = first.details?.meta?.minimized;
		expect(first.isError).toBe(true);
		expect(first.details?.exitCode).toBe(3);
		expect(text(first)).toContain("#1 error ×100");
		expect(text(first).match(/\[exit code 3\]/g)).toHaveLength(1);
		expect(text(first).match(/\[raw output: local:\/\/\d+\.log\]/g)).toHaveLength(1);
		expect(meta).toMatchObject({ filter: "digest", inputBytes: Buffer.byteLength(line) * 100 });
		expect(meta!.outputBytes).toBeLessThan(meta!.inputBytes);
		expect(await readDigestArtifact(session, spillUrl(meta!.artifactId))).toBe(line.repeat(100));
		messages.push({
			role: "toolResult",
			toolName: "bash",
			toolCallId: "one",
			timestamp: Date.now(),
			content: first.content,
			isError: true,
			details: first.details,
		});
		await emit(80, 3);
		const second = await call("two");
		expect(text(second)).toContain(`[baseline: ${spillUrl(meta!.artifactId)}]`);
		expect(text(second)).toContain("changed #1 error 100 -> 80");
		// The prior result was never delivered in this branch.
		const third = await call("three");
		expect(text(third)).not.toContain("[baseline:");
		expect(text(third)).toContain("#1 error ×80");
		messages.push({
			role: "toolResult",
			toolName: "bash",
			toolCallId: "three",
			timestamp: Date.now(),
			content: third.content,
			isError: true,
			details: third.details,
		});
		const original = await artifacts.getPath(third.details!.meta!.minimized!.artifactId);
		await Bun.write(original!, line.repeat(2));
		const fourth = await call("four");
		expect(text(fourth)).not.toContain("[baseline:");
		expect(text(fourth)).toContain("#1 error ×80");
	});

	it("reuses the complete spill for a worker's background completion without a second notice", async () => {
		await emit(2000);
		const pending = await call("job", { command }, true);
		const job = jobs.getJob(pending.details!.async!.jobId)!;
		await job.promise;
		expect(job.status).toBe("completed");
		expect(job.ownerId).toBe("Worker");
		expect(job.latestDetails?.meta?.truncation).toBeUndefined();
		expect(job.resultText).toContain("#1 error ×2000");
		expect(job.resultText?.match(/\[raw output: local:\/\/\d+\.log\]/g)).toHaveLength(1);
		const id = job.latestDetails!.meta!.minimized!.artifactId;
		expect(await spillFiles(artifacts)).toEqual([`${id}.log`]);
		expect(await readDigestArtifact(session, spillUrl(id))).toBe(line.repeat(2000));
	});

	it("leaves raw, bridged, excluded, machine-directed and unsavable outputs intact", async () => {
		await emit(60);
		const raw = await call("raw", { command, raw: true });
		expect(raw.details?.exitCode).toBe(0);
		expect(raw.details?.meta?.minimized).toBeUndefined();
		expect(text(raw)).toStartWith(line.repeat(60));
		const bridged = await new BashTool(session).execute("js-bash", { command });
		expect(text(bridged)).toStartWith(line.repeat(60));
		expect(text(await call("machine", { command: `${command} --json` }))).toStartWith(line.repeat(60));
		const settings = session.settings;
		session.settings = Settings.isolated({ "shellMinimizer.except": ["bun"] });
		expect(text(await call("excluded"))).toStartWith(line.repeat(60));
		session.settings = Settings.isolated({ "shellMinimizer.enabled": false });
		expect(text(await call("disabled"))).toStartWith(line.repeat(60));
		session.settings = settings;
		// A writable path outside the session artifact store is not a recoverable original.
		const other = new ArtifactManager(dir.join("unrelated-session"), null);
		session.allocateOutputArtifact = () => other.allocatePath();
		expect(text(await call("unreadable"))).toStartWith(line.repeat(60));
		expect(await spillFiles(other)).toHaveLength(1);
		expect(await spillFiles(artifacts)).toEqual([]);
	});

	it("keeps the unminimized capture and explicit status on raw job completion", async () => {
		await emit(100);
		const pending = await call("raw-job", { command, raw: true }, true);
		const job = jobs.getJob(pending.details!.async!.jobId)!;
		await job.promise;
		expect(job.latestDetails?.exitCode).toBe(0);
		expect(job.latestDetails?.meta?.minimized).toBeUndefined();
		expect(job.resultText).toStartWith(line.repeat(100));
	});
});

describe("bash toolchain environments", () => {
	it("passes both options through all schema variants", async () => {
		for (const hasUI of [true, false]) {
			for (const services of [true, false]) {
				session.hasUI = hasUI;
				session.settings = Settings.isolated({ "launch.enabled": services });
				const args = { command: "true", environment: "env://node", raw: true };
				const bash = await BUILTIN_TOOLS.bash(session);
				if (!bash) throw new Error("Missing built-in bash tool");
				const validated = validateAgentToolArguments(
					bash,
					{
						type: "toolCall",
						id: "schema",
						name: "bash",
						arguments: args,
					},
					"payload",
				);
				expect(validated).toMatchObject(args);
			}
		}
	});

	it("refuses non-local and interactive modes rather than dropping the handle", async () => {
		for (const extra of [{ target: "remote" }, { cwd: "/ssh:remote:/tmp" }, { name: "server" }, { pty: true }]) {
			await expect(call("unsupported", { command: "true", environment: "env://node", ...extra })).rejects.toThrow(
				"environment",
			);
		}
		await expect(call("unknown", { command: "true", environment: "env://invalid" })).rejects.toThrow("handle");
	});

	it.skipIf(!Bun.which("node"))("applies resolved PATH once without leaking shell changes either way", async () => {
		const environment = "env://node";
		const resolved = await resolveToolEnvironment(session, environment);
		await call("initial", { command: "export OMS_OUTER=original" });
		const scoped = await call("scoped", {
			command: `printf '%s|%s' "$OMS_OUTER" "$PATH"; export OMS_OUTER=leaked`,
			environment,
		});
		expect(text(scoped)).toStartWith(`|${resolved.PATH.slice(0, 128)}`);
		const following = await call("following", { command: `printf '%s' "$OMS_OUTER"` });
		expect(text(following)).toStartWith("original");
	});
});
