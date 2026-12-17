import { describe, expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import type { AgentToolResult } from "@oh-my-soup/pi-agent-core";
import { Settings } from "@oh-my-soup/pi-coding-agent/config/settings";
import { registerArtifactsDir } from "@oh-my-soup/pi-coding-agent/internal-urls/registry-helpers";
import { ArtifactManager } from "@oh-my-soup/pi-coding-agent/session/artifacts";
import { SessionManager } from "@oh-my-soup/pi-coding-agent/session/session-manager";
import type { ToolSession } from "@oh-my-soup/pi-coding-agent/tools";
import { resolveApproval } from "@oh-my-soup/pi-coding-agent/tools/approval";
import { ApprovalCache, ApprovalGrants, approvalGrantKey } from "@oh-my-soup/pi-coding-agent/tools/approval-cache";
import { DigestTool } from "@oh-my-soup/pi-coding-agent/tools/insight/digest";
import { readDigestArtifact } from "@oh-my-soup/pi-coding-agent/tools/insight/digest-artifacts";
import { OutputSink } from "@oh-my-soup/pi-coding-agent/tools/streaming-output";
import { ToolAbortError } from "@oh-my-soup/pi-coding-agent/tools/tool-errors";
import { dispatchXdevTool } from "@oh-my-soup/pi-coding-agent/tools/xdev";
import { countTokens, Encoding } from "@oh-my-soup/pi-natives";
import { spillFileName, spillUrl, TempDir } from "@oh-my-soup/pi-utils";

function session(dir: TempDir): ToolSession {
	return {
		cwd: dir.absolute(),
		hasUI: false,
		settings: Settings.isolated(),
		getSessionFile: () => null,
		getSessionSpawns: () => null,
	};
}

function text(result: AgentToolResult): string {
	return result.content.find(block => block.type === "text")!.text;
}

describe("digest", () => {
	it("expands persisted stack traces by occurrence, not the inline preview or a rerun", async () => {
		await using dir = await TempDir.create("@digest-expand-");
		const artifacts = new ArtifactManager(dir.join("artifacts"), null);
		const sink = new OutputSink({ allocateArtifact: () => artifacts.allocatePath() });
		const record = "error: invalid header\n    at parse (src/header.ts:27:11)\n";
		sink.push(record.repeat(30), { inline: "compact preview" });
		const output = await sink.dump();
		expect(output.output).not.toContain("src/header.ts");
		const source = spillUrl(output.artifactId!);
		const tool = new DigestTool({ ...session(dir), getArtifactManager: () => artifacts });
		const { result, xdev } = await dispatchXdevTool(
			{
				tools: new Map([[tool.name, tool]]),
				mountedNames: new Set([tool.name]),
				builtInNames: new Set([tool.name]),
				isActive: () => false,
			},
			tool.name,
			JSON.stringify({ source, mode: "errors" }),
			"summary",
		);
		expect(xdev.tier).toBe("read");
		expect(text(result)).toContain("#1");
		expect(result.details).toMatchObject({ groups: 1, meta: { source: { type: "internal", value: source } } });
		const first = await tool.execute("first", { source, mode: "expand", group: 1, budget: 64 });
		expect(countTokens(text(first), Encoding.O200kBase)).toBeLessThanOrEqual(64);
		expect(first.details?.omitted).toBeGreaterThan(0);
		const last = await tool.execute("last", { source, mode: "expand", group: 1, offset: 29 });
		expect(text(last)).toContain("at parse (src/header.ts:27:11)");
		expect(text(last).match(/invalid header/g)).toHaveLength(1);
		expect(last.details?.omitted).toBe(0);
	});

	it("requires both grants and expands resolved groups on the in-memory baseline", async () => {
		await using dir = await TempDir.create("@digest-delta-");
		const manager = SessionManager.inMemory(dir.absolute());
		try {
			const compare = spillUrl((await manager.saveArtifact("error: obsolete import\n"))!);
			const source = spillUrl((await manager.saveArtifact("error: missing header\n"))!);
			const tool = new DigestTool({ ...session(dir), getArtifactManager: () => manager.getArtifactManager() });
			const grants = new ApprovalGrants(new Set(), new ApprovalCache(dir.join("agent")));
			const params = { source, compare };
			grants.record(approvalGrantKey("read", source), tool.name, "session");
			expect(resolveApproval(tool, params, "always-ask-cached", {}, grants).policy).toBe("prompt");
			grants.record(approvalGrantKey("read", compare), tool.name, "session");
			expect(resolveApproval(tool, params, "always-ask-cached", {}, grants).policy).toBe("allow");
			const delta = await tool.execute("delta", params);
			expect(delta.details).toMatchObject({ source, compare, mode: "delta", groups: 2 });
			expect(text(delta)).toContain("new #1");
			expect(text(delta)).toContain("resolved baseline #1");
			const resolved = await tool.execute("resolved", { source: compare, mode: "expand", group: 1 });
			expect(text(resolved)).toContain("obsolete import");
			expect(text(resolved)).not.toContain("missing header");
		} finally {
			await manager.close();
		}
	});

	it("rejects NULs and counts UTF-8 bytes before digesting in-memory spills", async () => {
		await using dir = await TempDir.create("@digest-memory-");
		const manager = SessionManager.inMemory(dir.absolute());
		try {
			const tool = new DigestTool({ ...session(dir), getArtifactManager: () => manager.getArtifactManager() });
			const binary = (await manager.saveArtifact("trailing\0"))!;
			await expect(tool.execute("binary", { source: spillUrl(binary) })).rejects.toThrow("binary");
			const oversized = (await manager.saveArtifact("é".repeat(4 * 1024 * 1024 + 1)))!;
			await expect(tool.execute("oversized", { source: spillUrl(oversized) })).rejects.toThrow("8 MiB");
		} finally {
			await manager.close();
		}
	});

	it("never falls back to another registered session, staged writes, links or arbitrary paths", async () => {
		await using dir = await TempDir.create("@digest-access-");
		const other = new ArtifactManager(dir.join("foreign"), null);
		const id = await other.save("other session");
		const unregister = registerArtifactsDir(other.dir);
		try {
			const own = new ArtifactManager(dir.join("own"), null);
			await fs.mkdir(own.dir);
			const caller = { ...session(dir), getArtifactManager: () => own };
			const source = spillUrl(id);
			const file = (await other.getPath(id))!;
			for (const invalid of [
				file,
				`${source}:1-5`,
				`${source}/../0.log`,
				"local://%30.log",
				"local://0",
				"artifact://0",
			]) {
				await expect(readDigestArtifact(caller, invalid)).rejects.toThrow("bare session spill URL");
			}
			await expect(readDigestArtifact(caller, source)).rejects.toThrow("not found");
			await Bun.write(dir.join("own", `${spillFileName(id)}.tmp-pending`), "partial");
			await expect(readDigestArtifact(caller, source)).rejects.toThrow("not found");
			await fs.link(file, dir.join("own", spillFileName(id)));
			await expect(readDigestArtifact(caller, source)).rejects.toThrow("without links");
		} finally {
			unregister();
		}
	});

	it("refuses capped, binary and oversized evidence, including comparison inputs", async () => {
		await using dir = await TempDir.create("@digest-input-");
		const artifacts = new ArtifactManager(dir.join("artifacts"), null);
		const caller = { ...session(dir), getArtifactManager: () => artifacts };
		const tool = new DigestTool(caller);
		const source = spillUrl(await artifacts.save("error: current"));
		const sink = new OutputSink({
			allocateArtifact: () => artifacts.allocatePath(),
			artifactMaxBytes: 256,
			spillThreshold: 64,
		});
		sink.push("error: repeated\n".repeat(100));
		const capped = await sink.dump();
		expect(capped.artifactElidedBytes).toBeGreaterThan(0);
		await expect(tool.execute("delta", { source, compare: spillUrl(capped.artifactId!) })).rejects.toThrow(
			"truncated",
		);
		const binary = await artifacts.allocatePath();
		await Bun.write(binary.path, Uint8Array.of(0xff));
		await expect(readDigestArtifact(caller, spillUrl(binary.id))).rejects.toThrow("UTF-8");
		await fs.truncate(binary.path, 8 * 1024 * 1024 + 1);
		await expect(readDigestArtifact(caller, spillUrl(binary.id))).rejects.toThrow("8 MiB");
		await expect(tool.execute("abort", { source }, AbortSignal.abort())).rejects.toThrow(ToolAbortError);
	});
});
