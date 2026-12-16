import { Database } from "bun:sqlite";
import * as fs from "node:fs";
import * as path from "node:path";
import { ensureSqliteLockShim, isRecord, resolveEquivalentPath } from "@oh-my-soup/pi-utils";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import type { ToolSession } from "../index";
import { getReadTextFileBridge } from "../read-summary";

// One database per adopted artifact manager (including worker-thread children).
// Bump the namespace on parser, resolver, location or verification format changes.
const VERSION = `insight/1/${Bun.version}`;
const MAX_VALUE = 64 * 1024;
const MAX_PAGES = 8192;
const MAX_BATCH = 512 * 1024;
const HASH = /^[a-f0-9]{64}$/;

interface Location {
	directory: string;
	scope: string;
}

function location(session: ToolSession, root?: string): Location | undefined {
	try {
		const artifacts = session.getArtifactsDir?.();
		if (!artifacts || !path.isAbsolute(artifacts) || getReadTextFileBridge(session)) return;
		const owner = session.getArtifactManager?.()?.dir;
		if (owner && path.relative(owner, artifacts) !== "") return;
		if (fs.lstatSync(artifacts, { throwIfNoEntry: false })?.isSymbolicLink()) return;
		const canonical = resolveEquivalentPath(artifacts, { throughMissing: true });
		if (session.seanceSourceArtifactsDir && canonical === resolveEquivalentPath(session.seanceSourceArtifactsDir))
			return;
		root ??= fs.realpathSync(session.cwd);
		// Never let a project supply a writable cache, even via a linked ancestor
		// of a not-yet-created artifacts directory.
		function inside(workspace: string, candidate: string): boolean {
			const relative = path.relative(workspace, candidate);
			return !path.isAbsolute(relative) && relative !== ".." && !relative.startsWith(`..${path.sep}`);
		}
		if (inside(root, canonical) || inside(session.cwd, artifacts)) return;
		if (session.additionalDirectories?.some(dir => inside(resolveEquivalentPath(dir), canonical))) return;
		const directory = path.join(canonical, ".insight");
		const scope = new Bun.CryptoHasher("sha256")
			.update(VERSION)
			.update("\0")
			.update(directory)
			.update("\0")
			.update(root)
			.digest("hex");
		return { directory, scope };
	} catch {
		return;
	}
}

/** Opaque tree + real workspace identity, not an agent id or a source revision. */
export function getEvidenceScope(session: ToolSession): string | undefined {
	return location(session)?.scope;
}

function openDatabase(directory: string, create: boolean): Database | undefined {
	let db: Database | undefined;
	try {
		const artifacts = path.dirname(directory);
		if (path.relative(artifacts, resolveEquivalentPath(artifacts, { throughMissing: true })) !== "") return;
		if (create) fs.mkdirSync(artifacts, { recursive: true, mode: 0o700 });
		if (!fs.lstatSync(artifacts).isDirectory()) return;
		if (create) fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
		const dir = fs.lstatSync(directory);
		if (!dir.isDirectory() || (process.getuid && (dir.uid !== process.getuid() || (dir.mode & 0o077) !== 0))) return;
		const file = path.join(directory, "evidence.sqlite");
		for (const suffix of ["", "-journal", "-wal", "-shm"]) {
			const stat = fs.lstatSync(file + suffix, { throwIfNoEntry: false });
			if (stat && (!stat.isFile() || stat.nlink !== 1 || stat.size > MAX_PAGES * 4096)) return;
		}
		ensureSqliteLockShim();
		db = new Database(file, create ? { create: true } : { readonly: true });
		db.run("PRAGMA trusted_schema=OFF");
		db.run("PRAGMA busy_timeout=10");
		if (create) {
			db.run("PRAGMA page_size=4096");
			db.run(`PRAGMA max_page_count=${MAX_PAGES}`);
			db.run(`CREATE TABLE IF NOT EXISTS evidence (
				key TEXT UNIQUE NOT NULL, value TEXT NOT NULL, checksum TEXT NOT NULL, at INTEGER NOT NULL
			)`);
		}
		return db;
	} catch {
		db?.close();
		return;
	}
}

function checksum(key: string, value: string): string {
	return new Bun.CryptoHasher("sha256").update(key).update(value).digest("hex");
}

interface Row {
	value: string;
	checksum: string;
}

/** A disposable graph batch. Later synchronous symbol lookups share a connection
 * for the duration of their turn, never a process-lifetime handle to a session. */
export class EvidenceCache {
	readonly #location: Location;
	#db?: Database;
	#pending: [string, string, string, number][] = [];
	#bytes = 0;
	#graphBatch = true;
	#disabled = false;

	private constructor(location: Location) {
		this.#location = location;
	}

	static forSession(session: ToolSession, root?: string): EvidenceCache | undefined {
		const store = location(session, root);
		return store && new EvidenceCache(store);
	}

	get scope(): string {
		return this.#location.scope;
	}

	key(kind: string, identity: string): string {
		return new Bun.CryptoHasher("sha256").update(this.scope).update(kind).update("\0").update(identity).digest("hex");
	}

	#connection(create: boolean): Database | undefined {
		if (this.#db || this.#disabled) return this.#db;
		this.#db = openDatabase(this.#location.directory, create);
		if (!this.#db) this.#disabled = true;
		else if (!this.#graphBatch) queueMicrotask(() => this[Symbol.dispose]());
		return this.#db;
	}

	read(key: string, create = true): unknown {
		try {
			const row = this.#connection(create)
				?.query<Row, [string, number]>(
					"SELECT value, checksum FROM evidence WHERE key = ? AND length(CAST(value AS BLOB)) <= ?",
				)
				.get(key, MAX_VALUE);
			if (row && typeof row.value === "string" && checksum(key, row.value) === row.checksum)
				return JSON.parse(row.value);
		} catch {
			// Busy, corrupt, incomplete or foreign records are misses, not workspace gaps.
		}
	}

	write(key: string, payload: unknown, at = 0): void {
		if (!this.#connection(true)) return;
		const value = JSON.stringify(payload);
		const size = Buffer.byteLength(value);
		if (size > MAX_VALUE) return;
		this.#pending.push([key, value, checksum(key, value), at]);
		this.#bytes += size + 160;
		if (this.#bytes >= MAX_BATCH) this.#flush();
	}

	#flush(): void {
		const db = this.#db;
		if (!db || !this.#pending.length) return;
		try {
			db.transaction(() => {
				const pages = db.query<{ page_count: number }, []>("PRAGMA page_count").get()!.page_count;
				if (pages > MAX_PAGES * 0.8) {
					const free = db.query<{ freelist_count: number }, []>("PRAGMA freelist_count").get()!.freelist_count;
					if (pages - free > MAX_PAGES * 0.8) {
						db.run(`DELETE FROM evidence WHERE rowid IN (
							SELECT rowid FROM evidence ORDER BY at, rowid LIMIT (SELECT count(*) / 4 FROM evidence)
						)`);
					}
				}
				const insert = db.query(`INSERT INTO evidence (key, value, checksum, at) VALUES (?, ?, ?, ?)
					ON CONFLICT(key) DO UPDATE SET value=excluded.value, checksum=excluded.checksum, at=excluded.at
					WHERE excluded.at >= evidence.at`);
				for (const row of this.#pending) insert.run(...row);
			})();
		} catch {
			// Losing cache entries on contention or a full disk is preferable to blocking tools.
		} finally {
			this.#pending.length = 0;
			this.#bytes = 0;
		}
	}

	[Symbol.dispose](): void {
		this.#graphBatch = false;
		this.#flush();
		this.#db?.close();
		this.#db = undefined;
	}
}

export interface VerificationEvidence {
	revision: string;
	paths: string[];
	agent: string;
	at: number;
	passed: boolean;
	diagnostics: string[];
	selection: string;
}

const DIAGNOSTIC = /^(?:#\d+,)*#\d+ (?:[A-Z]{1,5}\d{1,6} )?sha256:[a-f0-9]{64}$/;
const localReports = new LRUCache<string, string>({ max: 64 });
const localReads = new WeakMap<VerificationEvidence, string>();

function safePath(file: unknown): file is string {
	return (
		typeof file === "string" &&
		file.length > 0 &&
		file.length <= 512 &&
		!/(?:^\/|[\\:\p{Cc}\p{Cf}]|(?:^|\/)\.{1,2}(?:\/|$))/u.test(file)
	);
}

function safeDiagnostic(text: unknown): text is string {
	return typeof text === "string" && text.length <= 512 && DIAGNOSTIC.test(text);
}

function report(value: unknown): VerificationEvidence | undefined {
	if (!isRecord(value)) return;
	const { revision, paths, agent, at, passed, diagnostics, selection } = value;
	if (
		typeof revision !== "string" ||
		!HASH.test(revision) ||
		typeof selection !== "string" ||
		!HASH.test(selection) ||
		typeof agent !== "string" ||
		!/^[\w.-]{1,96}$/.test(agent) ||
		typeof at !== "number" ||
		!Number.isSafeInteger(at) ||
		at <= 0 ||
		at > Date.now() ||
		typeof passed !== "boolean" ||
		!Array.isArray(paths) ||
		paths.length > 128 ||
		!paths.every(safePath) ||
		!Array.isArray(diagnostics) ||
		diagnostics.length > 32 ||
		!diagnostics.every(safeDiagnostic) ||
		(passed && diagnostics.length > 0)
	)
		return;
	return { revision, paths, agent, at, passed, diagnostics, selection };
}

/** The disk checksum detects damage, not forgery. Only this isolate's own
 * matching report can qualify for explicit historical reuse, never a gate. */
export function isLocalVerification(record: VerificationEvidence): boolean {
	const scope = localReads.get(record);
	return scope !== undefined && localReports.get(scope) === checksum(scope, JSON.stringify(record));
}

/** Return the latest run, including when stale. Consumers must compare both
 * revision and selection; an older exact match must not hide a newer failure. */
export async function readVerification(
	session: ToolSession,
	revision: string,
): Promise<VerificationEvidence | undefined> {
	using cache = EvidenceCache.forSession(session);
	if (!cache || !HASH.test(revision)) return;
	const record = report(cache.read(cache.key("verification", "latest"), false));
	if (record?.revision === revision) localReads.set(record, cache.scope);
	return record;
}

export async function writeVerification(session: ToolSession, record: VerificationEvidence): Promise<void> {
	using cache = EvidenceCache.forSession(session);
	if (!cache) return;
	localReports.delete(cache.scope);
	const safe = report({ ...record, diagnostics: record.diagnostics.slice(0, 32).filter(safeDiagnostic) });
	if (!safe) return;
	cache.write(cache.key("verification", "latest"), safe, safe.at);
	localReports.set(cache.scope, checksum(cache.scope, JSON.stringify(safe)));
}
