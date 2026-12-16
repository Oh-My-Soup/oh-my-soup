import * as natives from "@oh-my-soup/pi-natives";
import type { MinimizedMeta } from "@oh-my-soup/pi-tui/tools/output-meta";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import type { BashResult } from "../../exec/bash-executor";
import { cfgShellMinimizer } from "../../exec/settings";
import { nativeShapingOff } from "../../spotlight";
import type { ToolSession } from "..";
import { resolveArtifactSpillThreshold } from "../output-meta";
import { getToolConversationState, type ToolConversationState } from "../tool-state";
import { readDigestArtifact } from "./digest-artifacts";

export interface BashDigestRequest {
	command: string;
	cwd: string;
	environment?: string;
	overrides?: Record<string, string>;
	sessionId?: string;
	toolCallId: string;
}

interface Previous {
	artifactId: string;
	toolCallId: string;
	rawHash: string;
	bodyHash: string;
	bodyLength: number;
}

// Keep neither command/environment strings nor output in the conversation's history index.
const history = new WeakMap<ToolConversationState, LRUCache<string, Previous>>();

export async function saveBashOriginalArtifact(session: ToolSession, original: string): Promise<string | undefined> {
	try {
		const alloc = await session.allocateOutputArtifact?.("bash-original");
		if (!alloc?.path || !alloc.id) return;
		if ((await Bun.write(alloc.path, original)) === Buffer.byteLength(original)) return alloc.id;
	} catch {
		// No addressable original: the executor must keep its streamed copy.
	}
}

/** A cached id alone does not imply the model saw the report (background, pruning, branch switch). */
async function visibleBaseline(
	session: ToolSession,
	previous: Previous,
	signal?: AbortSignal,
): Promise<string | undefined> {
	const visible = session
		.getContextMessages?.()
		.some(
			message =>
				message.role === "toolResult" &&
				message.toolName === "bash" &&
				message.toolCallId === previous.toolCallId &&
				message.prunedAt === undefined &&
				message.content.some(
					block =>
						block.type === "text" &&
						block.text.length >= previous.bodyLength &&
						Bun.SHA256.hash(block.text.slice(0, previous.bodyLength), "hex") === previous.bodyHash,
				),
		);
	if (!visible) return;
	try {
		const text = await readDigestArtifact(session, `artifact://${previous.artifactId}`, signal);
		if (Bun.SHA256.hash(text, "hex") === previous.rawHash) return text;
	} catch {
		// Expired or incomplete baseline: show the current diagnostics on their own.
	}
}

/** Optional presentation only. No failure of storage or the native addon can replace a command result. */
export async function digestBashOutput(
	session: ToolSession,
	request: BashDigestRequest,
	result: BashResult,
	signal?: AbortSignal,
): Promise<{ text: string; minimized: MinimizedMeta } | undefined> {
	const { command, cwd, environment, overrides, sessionId, toolCallId } = request;
	const current = () => !signal?.aborted && (session.getSessionId?.() ?? undefined) === sessionId;
	if (
		result.cancelled ||
		result.timedOut ||
		result.exitCode === undefined ||
		result.images?.length ||
		result.artifactError ||
		result.artifactElidedBytes ||
		result.trace?.diags?.length ||
		result.outputBytes < 1024 ||
		command.length > 16 * 1024 ||
		!current() ||
		nativeShapingOff(session) ||
		typeof natives.digestOutput !== "function"
	)
		return;
	const settings = cfgShellMinimizer.get(session.settings);
	// Custom dispatch, exclusions and TOML pipelines belong to the shell. Don't second-guess
	// the identity of a wrapped command or undo a deliberate passthrough from those policies.
	if (!settings.enabled || settings.settingsPath || settings.only.length || settings.except.length) return;
	if (settings.legacyFilters ?? /^(?:1|true|yes)$/i.test(process.env.OMS_MINIMIZER_LEGACY_FILTERS?.trim() ?? ""))
		return;
	const inputBytes = result.minimized?.inputBytes ?? result.totalBytes;
	if (inputBytes > Math.min(settings.maxCaptureBytes, 8 * 1024 * 1024)) return;
	let artifactId = result.minimized?.artifactId ?? result.artifactId;
	if (!artifactId) {
		if (result.truncated || result.columnTruncatedLines || result.minimized || !session.allocateOutputArtifact)
			return;
	}
	try {
		const raw = artifactId ? await readDigestArtifact(session, `artifact://${artifactId}`, signal) : result.output;
		if (Buffer.byteLength(raw) !== inputBytes || !current()) return;
		const state = getToolConversationState(session);
		const key = Bun.SHA256.hash(JSON.stringify([sessionId, cwd, command, environment, overrides]), "hex");
		const previous = history.get(state)?.get(key);
		const compare = previous && (await visibleBaseline(session, previous, signal));
		if (!current()) return;
		const report = await natives.digestOutput({ text: raw, command, compare, signal });
		if (!report.eligible || !report.text || !current()) return;
		const body = report.text.trimEnd();
		const summary = compare && previous ? `[baseline: artifact://${previous.artifactId}]\n${body}` : body;
		const outputBytes = Buffer.byteLength(summary);
		// Compare against the actual inline body, not an arbitrarily large spill. Leave room
		// for the longest artifact footer, so the final cap cannot cut a replay reference.
		if (outputBytes + 48 > Math.min(result.outputBytes * 0.8, resolveArtifactSpillThreshold(session.settings)))
			return;
		if (natives.countTokens(summary) + 20 >= natives.countTokens(result.output)) return;
		if (!artifactId) {
			artifactId = await saveBashOriginalArtifact(session, raw);
			if (!artifactId || !current()) return;
			if ((await readDigestArtifact(session, `artifact://${artifactId}`, signal)) !== raw) return;
		}
		if (!current() || session.state !== state) return;
		const text = `${summary}\n[raw output: artifact://${artifactId}]`;
		if (session.getContextMessages) {
			let cache = history.get(state);
			if (!cache) {
				cache = new LRUCache({ max: 32 });
				history.set(state, cache);
			}
			cache.set(key, {
				artifactId,
				toolCallId,
				rawHash: Bun.SHA256.hash(raw, "hex"),
				bodyHash: Bun.SHA256.hash(text, "hex"),
				bodyLength: text.length,
			});
		}
		const filter = result.minimized ? `${result.minimized.filter}+digest` : "digest";
		return { text, minimized: { filter, inputBytes, outputBytes, artifactId } };
	} catch {
		// Stale native exports can be throwing stubs, not just undefined.
		return;
	}
}
