import * as fs from "node:fs/promises";
import { parseSpillUrl } from "@oh-my-soup/pi-utils";
import type { ArtifactManagerApi } from "../../session/artifacts";
import type { ToolSession } from "..";
import { throwIfAborted, ToolError } from "../tool-errors";

/** A bare session spill URL (`local://7.log`): no paths, no selectors. */
export const digestArtifactPattern = /^local:\/\/(?:0|[1-9]\d{0,15})\.log$/;
const MAX_BYTES = 8 * 1024 * 1024;
const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

function checkSize(source: string, size: number | bigint): void {
	if (size > MAX_BYTES) {
		throw new ToolError(`${source} exceeds 8 MiB. Use read with a range such as ${source}:raw:1-100.`);
	}
}

function binary(source: string): ToolError {
	return new ToolError(`${source} is binary or invalid UTF-8. Digest requires a text artifact.`);
}

async function readFile(
	manager: ArtifactManagerApi,
	id: string,
	source: string,
	signal?: AbortSignal,
): Promise<string> {
	// Only the published `<id>.log` is a source; a staged write is `<id>.log.tmp-…`.
	const file = await manager.getPath(id);
	throwIfAborted(signal);
	if (!file) throw new ToolError(`${source} not found. Use a completed spill from this session.`);
	const dir = manager.dir;
	const [root, before] = await Promise.all([fs.lstat(dir), fs.lstat(file, { bigint: true })]);
	if (!root.isDirectory() || !before.isFile() || before.nlink !== 1n) {
		throw new ToolError(`${source} must be a regular session spill without links.`);
	}
	checkSize(source, before.size);
	const { O_RDONLY, O_NOFOLLOW, O_NONBLOCK } = fs.constants;
	const handle = await fs.open(file, O_RDONLY | (O_NOFOLLOW ?? 0) | (O_NONBLOCK ?? 0));
	try {
		const changed = () => new ToolError(`${source} changed while reading. Wait for the completed artifact.`);
		const opened = await handle.stat({ bigint: true });
		if (!opened.isFile() || opened.dev !== before.dev || opened.ino !== before.ino || opened.nlink !== 1n) {
			throw changed();
		}
		// Never follow a growing file past the checked size or digest a short read.
		const bytes = Buffer.allocUnsafe(Number(before.size));
		let offset = 0;
		while (offset < bytes.length) {
			throwIfAborted(signal);
			const { bytesRead } = await handle.read(bytes, offset, bytes.length - offset, offset);
			if (!bytesRead) throw changed();
			offset += bytesRead;
		}
		const after = await handle.stat({ bigint: true });
		throwIfAborted(signal);
		if (after.size !== before.size || after.ctimeNs !== before.ctimeNs || after.mtimeNs !== before.mtimeNs) {
			throw changed();
		}
		try {
			return decoder.decode(bytes);
		} catch {
			throw binary(source);
		}
	} finally {
		await handle.close();
	}
}

/** Never use the URL registry here: another session can own the same numeric id. */
export async function readDigestArtifact(session: ToolSession, source: string, signal?: AbortSignal): Promise<string> {
	throwIfAborted(signal);
	const id = digestArtifactPattern.test(source) ? parseSpillUrl(source) : undefined;
	if (id === undefined) {
		throw new ToolError("Use a bare session spill URL such as local://0.log, without paths or selectors.");
	}
	const manager = session.getArtifactManager?.();
	if (!manager) throw new ToolError(`${source} not found. This session has no spill storage.`);
	let text: string;
	try {
		text = await readFile(manager, String(id), source, signal);
	} catch (error) {
		throwIfAborted(signal);
		if (error instanceof ToolError) throw error;
		throw new ToolError(`Cannot read ${source}. Use a completed spill from this session.`);
	}
	throwIfAborted(signal);
	if (text.includes("\0")) throw binary(source);
	if (/^\[ARTIFACT TRUNCATED:/m.test(text)) {
		throw new ToolError(`${source} is truncated. Use read for the retained fragments; digest requires full output.`);
	}
	return text;
}
