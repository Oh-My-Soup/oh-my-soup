import * as fs from "node:fs/promises";
import * as path from "node:path";
import type { ArtifactManagerApi } from "../../session/artifacts";
import type { ToolSession } from "..";
import { throwIfAborted, ToolError } from "../tool-errors";

export const digestArtifactPattern = /^artifact:\/\/(?:0|[1-9]\d{0,15})$/;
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
	dir: string,
	manager: ArtifactManagerApi | null | undefined,
	id: string,
	source: string,
	signal?: AbortSignal,
): Promise<string> {
	// A staged write also starts with the id. Only a published session log is a source.
	const files = await (manager?.listFiles() ?? fs.readdir(dir));
	throwIfAborted(signal);
	const prefix = `${id}.`;
	const name = files.find(file => file.startsWith(prefix) && /^\d+\.[\w-]{1,64}\.log$/.test(file));
	if (!name) throw new ToolError(`${source} not found. Use a completed artifact from this session.`);
	const file = path.join(dir, name);
	const [root, before] = await Promise.all([fs.lstat(dir), fs.lstat(file, { bigint: true })]);
	if (!root.isDirectory() || !before.isFile() || before.nlink !== 1n) {
		throw new ToolError(`${source} must be a regular session artifact without links.`);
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
	if (!digestArtifactPattern.test(source)) {
		throw new ToolError("Use a bare session artifact URL such as artifact://0, without paths or selectors.");
	}
	const id = source.slice("artifact://".length);
	const manager = session.getArtifactManager?.();
	const dir = manager?.dir ?? session.getArtifactsDir?.();
	let text: string;
	if (dir) {
		try {
			text = await readFile(dir, manager, id, source, signal);
		} catch (error) {
			throwIfAborted(signal);
			if (error instanceof ToolError) throw error;
			throw new ToolError(`Cannot read ${source}. Use a completed artifact from this session.`);
		}
	} else {
		const content = session.sessionManager?.getArtifactContent?.(id);
		if (content == null) throw new ToolError(`${source} not found. Use a completed artifact from this session.`);
		// Each UTF-16 unit accounts for at most three UTF-8 bytes.
		if (content.length > MAX_BYTES / 3) {
			checkSize(source, content.length > MAX_BYTES ? content.length : Buffer.byteLength(content));
		}
		if (!content.isWellFormed()) throw binary(source);
		text = content;
	}
	throwIfAborted(signal);
	if (text.includes("\0")) throw binary(source);
	if (/^\[ARTIFACT TRUNCATED:/m.test(text)) {
		throw new ToolError(`${source} is truncated. Use read for the retained fragments; digest requires full output.`);
	}
	return text;
}
