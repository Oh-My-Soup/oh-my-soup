import * as fs from "node:fs/promises";
import * as path from "node:path";
import { redactMemorySecrets } from "../memory-backend/redact";
import type { ClientBridge } from "../session/client-bridge";
import type { ToolSession } from "../tools";
import { approvalRestrictions, resolveApproval, resolveApprovalFromContext } from "../tools/approval";
import { eligibleFile } from "../tools/jfind/tree";

const MAX_BYTES = 1024 * 1024;
const decoder = new TextDecoder("utf-8", { fatal: true });
const sensitive =
	/(?:^|[./_-])(?:secrets?|credentials?|passwords?|tokens?|client[_-]secret|service[_-]account|id_(?:rsa|dsa|ecdsa|ed25519))(?:[./_-]|$)/i;
const deviceName = /^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\.|$)/i;

// ToolSession on retain, the live AgentSession on recall. A background check cannot ask for approval
// or substitute a local disk snapshot for the editor's buffer.
type EvidenceAccess = Pick<
	ToolSession,
	"settings" | "getEnabledToolNames" | "getClientBridge" | "isToolActive" | "toolAllowlist"
> & {
	readonly clientBridge?: ClientBridge;
};

function canRead(access: EvidenceAccess, cwd: string, absolute: string): boolean {
	const bridge = access.getClientBridge?.() ?? access.clientBridge;
	if (
		bridge?.capabilities.readTextFile ||
		bridge?.capabilities.requestPermission ||
		access.isToolActive?.("read") === false ||
		access.toolAllowlist?.includes("read") === false ||
		access.getEnabledToolNames?.().includes("read") === false
	)
		return false;
	const { approvalMode, userPolicies } = resolveApprovalFromContext(access);
	const approval = resolveApproval(
		{ name: "read", approval: "read", approvalCacheTargets: () => [absolute] },
		{ path: absolute },
		approvalMode,
		userPolicies,
		undefined,
		approvalRestrictions(access.settings, cwd),
	);
	return approval.policy === "allow";
}

/** Reapply every guard on recall: a persisted evidence path is not a trusted read grant. */
export async function evidenceDigest(cwd: string, file: string, access?: EvidenceAccess): Promise<string | undefined> {
	const snapshot = await readEvidence(cwd, file, access);
	if (snapshot) return Bun.SHA256.hash(snapshot.bytes, "hex");
	return undefined;
}

/** Only for transient source matching; callers must not persist text or pass it to a provider. */
export async function readEvidenceText(cwd: string, file: string, access: EvidenceAccess): Promise<string | undefined> {
	return (await readEvidence(cwd, file, access))?.text;
}

async function readEvidence(
	cwd: string,
	file: string,
	access?: EvidenceAccess,
): Promise<{ text: string; bytes: Buffer } | undefined> {
	if (
		!path.isAbsolute(cwd) ||
		typeof file !== "string" ||
		!file ||
		file.length > 1024 ||
		/[\\:*?"<>|\p{Cc}]/u.test(file) ||
		sensitive.test(file) ||
		!eligibleFile(file.toLowerCase(), 1, false)
	)
		return;
	const parts = file.split("/");
	if (parts.some(part => !part || part === "~" || /[. ]$/.test(part) || deviceName.test(part))) return;
	try {
		const absolute = path.join(cwd, file);
		if (access && !canRead(access, cwd, absolute)) return;
		if (!(await fs.lstat(cwd)).isDirectory()) return;
		const root = await fs.realpath(cwd);
		let current = root;
		for (let i = 0; i < parts.length - 1; i++) {
			current = path.join(current, parts[i]!);
			if (!(await fs.lstat(current)).isDirectory()) return;
		}
		const target = path.join(root, file);
		const stat = await fs.lstat(target, { bigint: true });
		if (!stat.isFile() || stat.nlink !== 1n || stat.size > MAX_BYTES) return;
		const { O_RDONLY, O_NOFOLLOW, O_NONBLOCK } = fs.constants;
		const handle = await fs.open(target, O_RDONLY | (O_NOFOLLOW ?? 0) | (O_NONBLOCK ?? 0));
		try {
			const opened = await handle.stat({ bigint: true });
			if (
				!opened.isFile() ||
				opened.nlink !== 1n ||
				opened.ino !== stat.ino ||
				opened.dev !== stat.dev ||
				opened.size !== stat.size ||
				path.relative(root, await fs.realpath(target)) !== path.normalize(file)
			)
				return;
			// Bound the read even if the file grows after stat. Reject concurrent edits rather than hash a torn snapshot.
			const bytes = Buffer.allocUnsafe(Number(opened.size));
			let offset = 0;
			while (offset < bytes.length) {
				const { bytesRead } = await handle.read(bytes, offset, bytes.length - offset, offset);
				if (!bytesRead) return;
				offset += bytesRead;
			}
			const after = await handle.stat({ bigint: true });
			if (after.size !== opened.size || after.ctimeNs !== opened.ctimeNs || after.mtimeNs !== opened.mtimeNs) return;
			const text = decoder.decode(bytes);
			if (/[^\P{Cc}\t\r\n]/u.test(text) || text.includes("PRIVATE KEY-----") || redactMemorySecrets(text) !== text)
				return;
			return { bytes, text };
		} finally {
			await handle.close();
		}
	} catch {
		// Missing, unreadable and unsafe evidence carry the same result, without exposing file details.
		return undefined;
	}
}
