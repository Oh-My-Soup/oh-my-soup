/**
 * Protocol handler for `ssh://host/path` URLs.
 *
 * Resolves a remote text file or directory listing on a pre-configured SSH host — or any
 * destination OpenSSH can resolve itself (e.g. a `~/.ssh/config` alias) — for
 * the read, search, and write tools, reusing the shared ControlMaster
 * connection in `../ssh/connection-manager`.
 *
 * A remote path resolves to a UTF-8 text file (≤ 1 MiB) or, when it is a
 * directory, a one-level listing. Binary/non-UTF-8 or oversized files are
 * rejected with an explicit error. This handler exposes no `sourcePath`;
 * structured directory entries let the URL filesystem traverse remote
 * contents without ever searching the rendered listing text.
 *
 * `loadCapability` is imported from `../capability` (not the `../discovery`
 * barrel) on purpose — pulling the barrel here would route
 * `path-utils -> internal-urls -> ssh-protocol -> discovery -> path-utils` and
 * eager-load every provider on any `path-utils` import. Runtime bootstraps the
 * SSH provider via `import "./discovery"` (sdk.ts) / `initializeWithSettings`
 * (main.ts) before any tool resolves.
 */
import { type ShellFsDirEntry, ShellFsFileType } from "@oh-my-soup/pi-natives";
import { $which } from "@oh-my-soup/pi-utils";
import * as capability from "../capability";
import { type SSHHost, sshCapability } from "../capability/ssh";
import type { ScopeLike } from "../config/registry";
import type { SSHConnectionTarget } from "../ssh/connection-manager";
import {
	listRemoteDir,
	peekRemoteHomeDirectory,
	RemoteEditPathError,
	type RemoteFileReadResult,
	type RemotePathKind,
	readRemoteFile,
	readRemoteFileForEdit,
	RemoteFileChangedError,
	sshTargetKey,
	statRemotePath,
	updateRemoteFileIfUnchanged,
	writeRemoteFile,
} from "../ssh/file-transfer";
import { resolveSshLocation, type SshLocation } from "../ssh/remote-path";
import { openSessions, type SSHSessionInfo } from "../ssh/sessions";
import { cfgSshMultiplexing } from "../ssh/settings";
import { parseTrampSshPath } from "../ssh/tramp-path";
import sshDoc from "../prompts/internal-urls/ssh.md" with { type: "text" };
import sshReferenceDoc from "../prompts/internal-urls/ssh-reference.md" with { type: "text" };
import { decodeUtf8Text } from "../tools/read-format";
import { contentTypeForPath, formatDirectoryListing } from "./filesystem-resource";
import { posixCksum, RemoteEditConflictError, RemoteEditMissingError } from "./remote-edit";
import type {
	InternalResource,
	InternalUrl,
	ProtocolHandler,
	RemoteEditHooks,
	RemoteEditLocation,
	ResolveContext,
	SchemeSpec,
	UrlCompletion,
	WriteContext,
} from "./types";

/** Largest remote text file `ssh://` will materialize (mirrors the local:// cap). */
const SSH_TEXT_MAX_BYTES = 1024 * 1024;

const SSH_AUTHORITY_RE = /^ssh:\/\/([^/?#]*)/i;

/**
 * Resolve an `ssh://` URL or TRAMP name (as the caller spelled it, `url.rawHref`) to its target and
 * absolute remote path — named sessions and configured hosts keep their credentials — plus the
 * caller's `ssh.multiplexing` opt-out (#17532).
 */
async function resolveLocation(
	input: string,
	context: Pick<ResolveContext, "cwd" | "signal"> | undefined,
	scope: ScopeLike | undefined,
): Promise<SshLocation> {
	const location = await resolveSshLocation(input, context?.cwd, context?.signal);
	// Without a caller scope only the env var can opt out.
	const multiplexing = scope ? cfgSshMultiplexing.get(scope) : cfgSshMultiplexing.envValue() !== false;
	return multiplexing ? location : { ...location, target: { ...location.target, multiplexing: false } };
}

/**
 * `ssh://<authority as written>/<absolute path>`, each path segment
 * percent-encoded, so every path spelling of one remote file (`/~/x`,
 * `/home/u/x`, `/home/u/%78`, a TRAMP name) reads back under one URL. A literal
 * leading `~` segment stays encoded (`/%7E`): `/~` spells HOME. The authority
 * keeps its case, so writes go back through the alias as written; mirrors are
 * keyed by {@link sshEditLocation} instead.
 */
function canonicalSshUrl(url: InternalUrl, absolute: string): string {
	const raw = url.rawHref ?? url.href;
	const authority = parseTrampSshPath(raw)?.authority ?? SSH_AUTHORITY_RE.exec(raw)?.[1] ?? url.host;
	let path = absolute.split("/").map(encodeURIComponent).join("/");
	if (path.startsWith("/~")) path = `/%7E${path.slice(2)}`;
	return `ssh://${authority}${path}`;
}

/**
 * The edit location of `absolute` on the destination `url` resolved to: keyed by
 * that destination and the absolute path, so authorities that differ only in case
 * (`ssh://Prod/x`, `ssh://prod/x`) share one mirror and one tag.
 */
function sshEditLocation(url: InternalUrl, target: SSHConnectionTarget, absolute: string): RemoteEditLocation {
	return { url: canonicalSshUrl(url, absolute), target: sshTargetKey(target), path: absolute };
}

/** UTF-8 text of `bytes` with any BOM kept, so a mirror edit writes it back; `null` for binary/non-UTF-8 bytes. */
function decodeEditableText(bytes: Uint8Array): string | null {
	if (bytes.indexOf(0) !== -1) return null;
	try {
		return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
	} catch {
		return null;
	}
}

/** Model-facing refusal for an edit transfer on `url`. */
function editTransferError(error: unknown, url: string): unknown {
	if (error instanceof RemoteFileChangedError) return new RemoteEditConflictError(url);
	if (!(error instanceof RemoteEditPathError)) return error;
	switch (error.kind) {
		case "missing":
			return new RemoteEditMissingError(url);
		case "symlink":
			return new Error(
				`${url} is a symbolic link${error.linkTarget ? ` to ${error.linkTarget}` : ""}; edit does not write through symbolic links. Edit the link's target instead.`,
			);
		case "directory":
			return new Error(`${url} is a directory`);
		case "special":
			return new Error(`${url} is not a regular file (FIFO, socket, or device)`);
	}
}

/** Load the configured SSH hosts from the `ssh` capability (`ssh.json` files and `~/.ssh/config` aliases). */
export async function loadConfiguredHosts(cwd?: string): Promise<SSHHost[]> {
	const { items } = await capability.loadCapability<SSHHost>(sshCapability.id, cwd ? { cwd } : {});
	return items;
}

/** One-line address for a host, e.g. `deploy@10.0.0.1:2222`. */
export function hostAddress(host: SSHHost): string {
	return `${host.username ? `${host.username}@` : ""}${host.host}${host.port ? `:${host.port}` : ""}`;
}

/** Render the host index for a bare `ssh://` read: open sessions first, then configured hosts (markdown with per-host links). */
function formatHostIndex(hosts: readonly SSHHost[], sessions: readonly SSHSessionInfo[]): string {
	if (hosts.length === 0 && sessions.length === 0) {
		return "# SSH hosts\n\nNo SSH sessions are open and no hosts are configured. Open a session with the ssh device (`write xd://ssh`), add hosts to an `ssh.json` capability file or as `Host` entries in `~/.ssh/config`, or read `ssh://<host>/<path>` with any destination OpenSSH can resolve.\n";
	}
	const sessionLines = sessions.map(
		session =>
			`- [${session.name}](ssh://${encodeURIComponent(session.name)}/) — \`${session.address}\` (${session.auth} auth)`,
	);
	const hostLines = hosts.map(host => {
		const addr = hostAddress(host);
		const suffix = addr === host.name ? "" : ` — \`${addr}\``;
		const desc = host.description ? ` (${host.description})` : "";
		return `- [${host.name}](ssh://${encodeURIComponent(host.name)}/)${suffix}${desc}`;
	});
	const sections: string[] = ["# SSH hosts", ""];
	if (sessionLines.length > 0) {
		sections.push(`${sessions.length} open session${sessions.length === 1 ? "" : "s"}:`, "", ...sessionLines, "");
	}
	if (hostLines.length > 0) {
		sections.push(`${hosts.length} configured host${hosts.length === 1 ? "" : "s"}:`, "", ...hostLines, "");
	}
	return sections.join("\n");
}

export class SshProtocolHandler implements ProtocolHandler {
	readonly scheme = "ssh";
	readonly spec: SchemeSpec = {
		backing: "remote",
		selectors: "lines",
		portAuthority: true,
		immutable: false,
		readTier: "exec",
		write: { via: "handler", payload: "text", scope: "workspace", tier: () => "exec", edits: "update" },
	};

	/**
	 * `edit` patches a local mirror keyed by the resolved destination and the
	 * absolute path: it fetches the file and its checksum only once the edit runs,
	 * and writes back in place only while the remote bytes still match what it fetched.
	 */
	readonly edit: RemoteEditHooks = {
		locate: async (url, context, options) => {
			const raw = url.rawHref ?? url.href;
			if (options?.localOnly) {
				const tramp = parseTrampSshPath(raw);
				if (tramp) {
					// A home-relative TRAMP name needs the remote HOME, which only the host can answer.
					if (!tramp.remotePath.startsWith("/")) return undefined;
				} else {
					const rawPath = url.rawPathname ?? url.pathname;
					if (rawPath === "/~" || rawPath.startsWith("/~/")) {
						// Resolve the destination alone (the root path needs no HOME) and answer from the cache.
						const authority = SSH_AUTHORITY_RE.exec(raw)?.[1] ?? url.host;
						const { target } = await resolveLocation(`ssh://${authority}/`, context, context?.settings);
						if (peekRemoteHomeDirectory(target) === undefined) return undefined;
					}
				}
			}
			const { target, remotePath } = await resolveLocation(raw, context, context?.settings);
			return sshEditLocation(url, target, remotePath);
		},
		fetch: async (url, context) => {
			const { target, remotePath } = await resolveLocation(url.rawHref ?? url.href, context, context?.settings);
			const location = sshEditLocation(url, target, remotePath);
			const canonical = location.url;
			let file: RemoteFileReadResult;
			try {
				file = await readRemoteFileForEdit(target, remotePath, {
					maxBytes: SSH_TEXT_MAX_BYTES,
					signal: context?.signal,
				});
			} catch (error) {
				throw editTransferError(error, canonical);
			}
			if (file.truncated) {
				throw new Error(
					`${canonical} exceeds the 1 MiB limit; ssh:// edits text files up to 1 MiB — use an sshfs mount for larger files`,
				);
			}
			const content = decodeEditableText(file.bytes);
			if (content === null)
				throw new Error(`${canonical} is a binary or non-UTF-8 file; ssh:// edits UTF-8 text only`);
			return { ...location, content, checksum: posixCksum(file.bytes) };
		},
		update: async (url, content, checksum, context) => {
			const { target, remotePath } = await resolveLocation(url.rawHref ?? url.href, context, context?.session);
			try {
				await updateRemoteFileIfUnchanged(target, remotePath, new TextEncoder().encode(content), checksum, {
					signal: context?.signal,
				});
			} catch (error) {
				throw editTransferError(error, canonicalSshUrl(url, remotePath));
			}
		},
	};

	/** Advertised only when an `ssh` client is on PATH. */
	promptDoc(): string | undefined {
		return $which("ssh") ? sshDoc.trim() : undefined;
	}

	promptReference(): string | undefined {
		return $which("ssh") ? sshReferenceDoc.trim() : undefined;
	}

	async resolve(url: InternalUrl, context?: ResolveContext): Promise<InternalResource> {
		// Bare `ssh://` (or `ssh:///`) with no host lists the configured hosts. A
		// host-less URL that still carries a path (`ssh:///etc/hosts`) is malformed —
		// reject it instead of silently dropping the path and listing hosts.
		if (!(url.rawHost || url.hostname)) {
			const rawPath = url.rawPathname ?? url.pathname;
			if (rawPath && rawPath !== "/") {
				throw new Error(
					`ssh:// requires a host before the path: ssh://<host>${rawPath} (host-less ssh://${rawPath} is not valid)`,
				);
			}
			return this.#resolveHostIndex(url, context?.cwd);
		}
		const { target, remotePath } = await resolveLocation(url.rawHref ?? url.href, context, context?.settings);
		// Classify before reading. A FIFO with no writer would block `head` until the
		// timeout, and a device (e.g. /dev/zero) would stream the whole probe, so a
		// special file must fail fast. Only a regular file is read; a directory lists.
		// `missing`/stat-failure falls through to the read so its original remote stderr
		// (e.g. "No such file or directory") still surfaces.
		let kind: RemotePathKind | undefined;
		try {
			kind = await statRemotePath(target, remotePath, { signal: context?.signal });
		} catch {
			// stat failed (host/connection issue) — fall through; the read gives a clearer error.
		}
		if (kind === "directory") {
			return this.#resolveDirectory(target, remotePath, url, context?.signal, context?.skipDirectoryListing);
		}
		if (kind === "other") {
			throw new Error(
				`ssh://: ${remotePath} is not a regular file (FIFO, socket, or device); ssh:// reads UTF-8 text files only — use \`bash\` with a remote SSH command for special files`,
			);
		}
		const fileResult = await readRemoteFile(target, remotePath, {
			maxBytes: SSH_TEXT_MAX_BYTES,
			signal: context?.signal,
		});
		if (fileResult.truncated) {
			throw new Error(
				`ssh://: ${remotePath} exceeds the 1 MiB limit; ssh:// supports text files up to 1 MiB — use an sshfs mount for larger files`,
			);
		}
		const content = decodeUtf8Text(fileResult.bytes);
		if (content === null) {
			throw new Error(
				`ssh://: ${remotePath} is a binary or non-UTF-8 file; ssh:// supports UTF-8 text only — use \`bash\` with a remote SSH command or an \`sshfs\` mount`,
			);
		}
		// No `sourcePath`: keeps search on the virtual-resource path so the
		// displayed/searched resource stays `ssh://…` instead of a temp path.
		return {
			url: url.rawHref ?? url.href,
			content,
			contentType: contentTypeForPath(remotePath),
			size: fileResult.bytes.length,
		};
	}

	/** Resolve a remote directory to a rendered one-level listing for read. */
	async #resolveDirectory(
		target: SSHConnectionTarget,
		remotePath: string,
		url: InternalUrl,
		signal?: AbortSignal,
		skipListing?: boolean,
	): Promise<InternalResource> {
		// Metadata consumers need only the directory shape, not its rendered text.
		const entries = skipListing ? undefined : await listRemoteDir(target, remotePath, { signal });
		const content = entries
			? formatDirectoryListing(
					entries.map(entry => ({
						name: entry.name,
						isDirectory: entry.fileType === ShellFsFileType.Dir,
					})),
				)
			: "";
		return {
			url: url.rawHref ?? url.href,
			content,
			contentType: "text/plain",
			size: Buffer.byteLength(content, "utf-8"),
			immutable: true,
			isDirectory: true,
		};
	}

	/** Immediate remote entries for native traversal; paths and results remain ssh:// URLs. */
	async readDirectory(url: InternalUrl, context?: ResolveContext): Promise<ShellFsDirEntry[]> {
		const { target, remotePath } = await resolveLocation(url.rawHref ?? url.href, context, context?.settings);
		return listRemoteDir(target, remotePath, { signal: context?.signal });
	}

	/** Resolve a bare `ssh://` to a listing of open sessions and configured hosts (immutable; plain virtual text, so `search` can still grep host names). */
	async #resolveHostIndex(url: InternalUrl, cwd?: string): Promise<InternalResource> {
		const content = formatHostIndex(await loadConfiguredHosts(cwd), openSessions());
		return {
			url: url.rawHref ?? url.href,
			content,
			contentType: "text/markdown",
			size: Buffer.byteLength(content, "utf-8"),
			immutable: true,
		};
	}

	/** Autocomplete the host segment of `ssh://` with the open sessions and configured SSH hosts. */
	async complete(_query?: string, context?: ResolveContext): Promise<UrlCompletion[]> {
		const hosts = await loadConfiguredHosts(context?.cwd);
		return [
			...openSessions().map(session => ({
				value: encodeURIComponent(session.name),
				label: session.name,
				description: `${session.address} (open session)`,
			})),
			...hosts.map(host => ({
				value: encodeURIComponent(host.name),
				label: host.name,
				description: host.description ?? hostAddress(host),
			})),
		];
	}

	async write(url: InternalUrl, content: string, context?: WriteContext): Promise<void> {
		const { target, remotePath } = await resolveLocation(url.rawHref ?? url.href, context, context?.session);
		await writeRemoteFile(target, remotePath, new TextEncoder().encode(content), { signal: context?.signal });
	}
}
