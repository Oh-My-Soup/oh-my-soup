import * as path from "node:path";
import { isRecord } from "@oh-my-soup/pi-utils";
import { classifyGroupedLines } from "../../ui/tools/grouped-output";
import type { ToolSession } from "..";
import { HASHLINE_TAG_SUFFIX_RE } from "../hashline-format";
import { writeDeviceDispatch } from "../resolve";

interface Excerpt {
	path: string;
	tag: string;
	lines: Map<number, string>;
}

/** Only the model-facing body is evidence. Neither displayContent nor a snapshot proves any row survived. */
export function* visibleExcerpts(session: ToolSession, file?: string): Generator<Excerpt> {
	for (const message of session.getContextMessages?.() ?? []) {
		if (message.role !== "toolResult" || message.isError || message.prunedAt !== undefined) continue;
		const device = writeDeviceDispatch(message.toolName, message);
		const tool = device?.mode === "execute" ? device.tool : message.toolName;
		if (tool !== "read" && tool !== "grep" && tool !== "context" && tool !== "slice") continue;
		const details = device ? device.inner : message.details;
		if (isRecord(details) && details.raw) continue;
		for (const block of message.content) {
			if (block.type !== "text") continue;
			const rows = block.text.split("\n");
			const grouped = tool === "grep" && /^#+ /m.test(block.text) ? classifyGroupedLines(rows) : undefined;
			let excerpt: Excerpt | undefined;
			for (const [i, row] of rows.entries()) {
				const group = grouped?.[i];
				if (row.startsWith("[") || (group && group.kind !== "content")) {
					if (excerpt?.lines.size) yield excerpt;
					excerpt = undefined;
					const header = row.startsWith("[") && row.endsWith("]") ? row.slice(1, -1) : undefined;
					const suffix = HASHLINE_TAG_SUFFIX_RE.exec(header ?? row);
					if (!suffix) continue;
					// Grouped file headers carry their cwd-relative display path; URL headers name no file.
					const name = header?.slice(0, suffix.index) ?? (group?.url ? undefined : group?.path);
					if (!name || name.includes("://") || name.startsWith("~/")) continue;
					const relative = path.relative(session.cwd, path.resolve(session.cwd, name)).replaceAll(path.sep, "/");
					if (file !== undefined && relative !== file) continue;
					excerpt = { path: relative, tag: suffix[0].slice(1), lines: new Map() };
				} else if (excerpt) {
					// Summary ranges (N-M:), plain gutters (N|), notices and gaps are not source rows.
					const prefix = /^[ *]?([1-9]\d*):/.exec(row);
					if (prefix) excerpt.lines.set(Number(prefix[1]), row.slice(prefix[0].length));
				}
			}
			// A deletion can leave no source rows. Its header advances the diff baseline but proves no coverage.
			if (excerpt && (excerpt.lines.size || tool === "context")) yield excerpt;
		}
	}
}

/** Rebuild per call: removing a tool result from the live window immediately restores its rows. */
export function visibleLines(session: ToolSession): (path: string, line: number, text: string) => boolean {
	const files = new Map<string, Map<number, string>>();
	for (const excerpt of visibleExcerpts(session)) {
		const lines = files.get(excerpt.path);
		if (!lines) files.set(excerpt.path, excerpt.lines);
		else {
			for (const [line, text] of excerpt.lines) lines.set(line, text);
		}
	}
	return (file, line, text) => files.get(file)?.get(line) === text;
}
