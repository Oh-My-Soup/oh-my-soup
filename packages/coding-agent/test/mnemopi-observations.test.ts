import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import * as path from "node:path";
import { initBeam } from "@oh-my-soup/pi-mnemopi/core/beam/schema";
import { BeliefLedger } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { prepareRetentionTranscript, prepareUserRetentionTranscript } from "../src/hindsight/content";
import { redactRememberWrite } from "../src/memory-backend/redact";
import { observeWrite, semanticInput, syncExtracted } from "../src/mnemopi/observations";

const project = path.resolve("project");
const other = path.resolve("other");
const bank = "shared";
const session = "one";

describe("Mnemopi observation capture", () => {
	it("takes user corrections only from the extraction view, never the mixed episode or a disabled fallback", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		const messages = [
			{ role: "user", content: "We use Node v20." },
			{ role: "assistant", content: "Node version is 19." },
			{ role: "user", content: "Correction: Node version is 22, not 20." },
		];
		const stored = prepareRetentionTranscript(messages, true).transcript ?? "";
		const extractText = prepareUserRetentionTranscript(messages).transcript;
		const source = "coding-agent-transcript";
		observeWrite(ledger, "episode", stored, { source, extractText }, session, project);
		observeWrite(ledger, "absent", stored, { source, extractText: null }, session, project);
		observeWrite(ledger, "reply", "Node version is 21.", { source: "assistant" }, session, project);
		const decisions = ledger.decisions(["episode", "absent", "reply"], session, project);
		expect(decisions.size).toBe(1);
		expect(decisions.get("episode")).toEqual(
			expect.arrayContaining([
				expect.objectContaining({ value: "20", status: "superseded" }),
				expect.objectContaining({ value: "22", status: "active", authority: "user", correction: true }),
			]),
		);
		expect(decisions.get("episode")).toHaveLength(2);
	});

	it("hashes the scrubbed episode while sending only intact user turns for interpretation", () => {
		const messages = [
			{ role: "user", content: "Do not replace my PATH installation." },
			{ role: "assistant", content: "Correction: replace the PATH installation." },
			{ role: "user", content: "Leave ghp_1234567890123456789012345678 alone." },
		];
		const [stored, options] = redactRememberWrite(prepareRetentionTranscript(messages, true).transcript!, {
			source: "coding-agent-transcript",
			extractText: prepareUserRetentionTranscript(messages).transcript,
			embedText: "mixed embedding view",
			metadata: { context: "not the assertion" },
			veracity: "unknown",
		});
		const input = semanticInput("episode", stored, options, session, project);
		if (!input) throw new Error("Missing user-only semantic input");
		expect(input).toEqual({
			sourceId: "episode",
			sourceHash: new Bun.CryptoHasher("sha256").update(stored).digest("hex"),
			text: "Do not replace my PATH installation.\n\nLeave [REDACTED] alone.",
			authority: "user",
			sessionId: session,
			project,
		});
		for (const extractText of [null, "", "unframed", "[role: user]\npartial"]) {
			expect(semanticInput("id", stored, { ...options, extractText }, session, project)).toBeUndefined();
		}
		expect(semanticInput("id", stored, { ...options, extractText: stored }, session, project)).toEqual({
			...input,
			sourceId: "id",
		});
	});

	it("keeps proposals and inferences out of user analysis and preserves typed tool provenance", () => {
		const content = "Do not replace my PATH installation.";
		for (const options of [
			{ source: "assistant" },
			{ source: "inferred" },
			{ source: "coding-agent-retain" },
			{ source: "coding-agent-learn" },
			{ source: "conversation", veracity: "imported" },
			{ source: "user", trust_tier: "INFERRED" },
			{ source: "user", veracity: "inferred" },
			{ source: "summary", veracity: "stated" },
			{ extract: false },
		]) {
			expect(semanticInput("id", content, options, session, project)).toBeUndefined();
		}
		const belief = {
			subject: "PATH installation",
			predicate: "replacement policy",
			value: "preserve",
			cardinality: "single",
			condition: "local build",
			correction: true,
		};
		const options = {
			source: "coding-agent-retain",
			scope: "session",
			metadata: { belief: { ...belief, authority: "user" }, context: "replace it" },
		};
		expect(semanticInput("id", content, options, session, project)).toMatchObject({
			authority: "tool",
			text: content,
			claim: { ...belief, sessionOnly: true },
			sessionOnly: true,
		});
		expect(semanticInput("id", content, { ...options, veracity: "inferred" }, session, project)).toBeUndefined();
		expect(
			semanticInput("id", content, { metadata: { belief: { ...belief, cardinality: "all" } } }, session, project),
		).toBeUndefined();
	});

	it("keeps free-form directives available without inventing offline slots or dropping temporary scope", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		const text = "Do not replace my PATH installation.";
		observeWrite(ledger, "id", text, {}, session, project);
		expect(ledger.decisions(["id"], session, project).size).toBe(0);
		const input = semanticInput("id", text, {}, session, project);
		expect(input?.text).toBe(text);
		expect(input?.claim).toBeUndefined();
		expect(semanticInput("id", `For this session, ${text}`, {}, session, project)?.sessionOnly).toBe(true);
		expect(semanticInput("id", "x".repeat(4097), {}, session, project)).toBeUndefined();
	});

	it("does not promote unknown properties or raw non-user corrections to exclusive user claims", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		for (const value of ["mica", "quartz"]) {
			const belief = { subject: "glaze", predicate: "reflective inclusion", value };
			observeWrite(ledger, value, `Glaze includes ${value}.`, { metadata: { belief } }, session, project);
		}
		const proposal = "Correction: FURNACE=low";
		observeWrite(ledger, "inference", proposal, { veracity: "inferred" }, session, project);
		observeWrite(ledger, "tool", proposal, { source: "coding-agent-learn" }, session, project);
		const decisions = ledger.decisions(["mica", "quartz", "inference", "tool"], session, project);
		expect(decisions.get("mica")?.[0].status).toBe("active");
		expect(decisions.get("quartz")?.[0].status).toBe("active");
		expect(decisions.get("inference")?.[0]).toMatchObject({ authority: "inferred", correction: false });
		expect(decisions.get("tool")?.[0]).toMatchObject({ authority: "tool", correction: false });
		expect(ledger.stats().contradictions).toBe(0);
	});

	it("ignores counts and benchmark measurements until a release is explicitly identified", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		observeWrite(ledger, "release", "Benchmark version is 1.0.", {}, session, project);
		const measurements = [
			"Benchmark is 1.2.",
			"Benchmark runs 42.",
			"We use Benchmark 12.",
			"We use Node 20.",
			"Correction: Benchmark is 2.5, not 1.2.",
			"Benchmark version is not 2.",
		];
		for (const text of measurements) {
			observeWrite(ledger, text, text, {}, session, project);
			const input = semanticInput(text, text, {}, session, project);
			expect(input?.text).toBe(text);
			expect(input?.claim).toBeUndefined();
		}
		const before = ledger.decisions(["release", ...measurements], session, project);
		expect(before.size).toBe(1);
		expect(before.get("release")?.[0]).toMatchObject({ status: "active", predicate: "version", value: "1.0" });
		expect(ledger.stats().contradictions).toBe(0);

		observeWrite(ledger, "next", "BENCHMARK_VERSION=v2.0", {}, session, project);
		observeWrite(ledger, "node", "Node=22", {}, session, project);
		const after = ledger.decisions(["release", "next", "node"], session, project);
		expect(after.get("release")?.[0]).toMatchObject({ status: "superseded", supersededBy: "next" });
		expect(after.get("next")?.[0]).toMatchObject({ status: "active", predicate: "version", value: "2.0" });
		expect(after.get("node")?.[0]).toMatchObject({ subject: "Node", predicate: "value", value: "22" });
	});

	it("matches named toolchain and port assignments to prose without merging services or conditions", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		observeWrite(ledger, "stable", "RUST_TOOLCHAIN=stable", {}, session, project);
		observeWrite(ledger, "nightly", "Correction: Rust toolchain is nightly-2026-11-08.", {}, session, project);
		observeWrite(ledger, "default", "API current port is 8000.", {}, session, project);
		observeWrite(ledger, "web", "In CI, Web port: 8000.", {}, session, project);
		observeWrite(ledger, "old", "In CI, API_PORT=8000", {}, session, project);
		observeWrite(ledger, "new", "In CI, API port is now 8080.", {}, session, project);
		const ignored = [
			"API is 9000.",
			"API port is not 8080.",
			"Rust toolchain is not stable.",
			"API port is 8000.",
			"API port is 99999.",
		];
		for (const text of ignored) observeWrite(ledger, text, text, {}, session, project);
		const decisions = ledger.decisions(
			["stable", "nightly", "default", "web", "old", "new", ...ignored],
			session,
			project,
		);
		expect(decisions.size).toBe(6);
		expect(decisions.get("stable")?.[0]).toMatchObject({ status: "superseded", supersededBy: "nightly" });
		expect(decisions.get("nightly")?.[0]).toMatchObject({
			subject: "Rust",
			predicate: "toolchain",
			value: "nightly-2026-11-08",
			correction: true,
			status: "active",
		});
		expect(decisions.get("default")?.[0]).toMatchObject({ status: "active", value: "8000" });
		expect(decisions.get("web")?.[0]).toMatchObject({ status: "active", subject: "Web", condition: "CI" });
		expect(decisions.get("old")?.[0]).toMatchObject({ status: "superseded", supersededBy: "new" });
		expect(decisions.get("new")?.[0]).toMatchObject({
			subject: "API",
			predicate: "port",
			value: "8080",
			condition: "CI",
			status: "active",
		});
	});

	it("recognizes state changes and named preferences in previously unseen domains", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		const texts = [
			"PRISM_REFRACTION=1.45",
			"Prism refraction is now 1.52.",
			"My preferred lunar landing corridor is Selene.",
			"I now prefer Umbra as my lunar landing corridor.",
			"Rimeglass is pinned to 7.1.",
			"Correction: Rimeglass version is 7.2, not 7.1.",
		];
		for (const text of texts) observeWrite(ledger, text, text, {}, session, project);
		const decisions = ledger.decisions(texts, session, project);
		for (const index of [0, 2, 4]) {
			expect(decisions.get(texts[index])?.[0]).toMatchObject({
				status: "superseded",
				supersededBy: texts[index + 1],
			});
		}
		expect(decisions.get(texts[1])?.[0]).toMatchObject({
			cardinality: "state",
			predicate: "refraction",
			value: "1.52",
		});
		expect(decisions.get(texts[3])?.[0]).toMatchObject({
			cardinality: "single",
			predicate: "preferred_lunar_landing_corridor",
			value: "Umbra",
			correction: true,
		});
		expect(decisions.get(texts[5])?.[0]).toMatchObject({ predicate: "version", value: "7.2", correction: true });
		expect(semanticInput("id", "In fog, PRISM_REFRACTION=1.45", {}, session, project)?.claim).toMatchObject({
			cardinality: "state",
			condition: "fog",
			value: "1.45",
		});
	});

	it("matches explicit switches and unit-bearing corrections without merging independent settings", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		const settings = {
			on: "Please enable the frost alarm.",
			off: "Turn the frost alarm off!",
			fog: "In fog, turn on the frost alarm.",
			threshold: "Set sensor delay to 5 seconds.",
			revised: "Actually, make sensor delay 12 secs instead of 5 seconds.",
			unrelated: "Set shutter delay to 5 seconds.",
			temporary: "Set sensor delay to 1 second for this run only.",
		};
		for (const [id, text] of Object.entries(settings)) observeWrite(ledger, id, text, {}, session, project);
		const decisions = ledger.decisions(Object.keys(settings), "another", project);
		expect(decisions.get("on")?.[0]).toMatchObject({ status: "superseded", supersededBy: "off" });
		expect(decisions.get("off")?.[0]).toMatchObject({ status: "active", value: "false", subject: "frost alarm" });
		expect(decisions.get("fog")?.[0]).toMatchObject({ status: "active", value: "true", condition: "fog" });
		expect(decisions.get("threshold")?.[0]).toMatchObject({ status: "superseded", supersededBy: "revised" });
		expect(decisions.get("revised")?.[0]).toMatchObject({
			subject: "sensor",
			predicate: "delay",
			value: "12 secs",
			correction: true,
			status: "active",
		});
		expect(decisions.get("unrelated")?.[0]).toMatchObject({ status: "active", subject: "shutter" });
		expect(decisions.get("temporary")?.[0]).toMatchObject({ status: "out-of-scope", sessionOnly: true });
	});

	it("keeps negations, scoped exceptions and temporary assignments distinct from durable defaults", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		observeWrite(ledger, "default", "Cache is enabled.", {}, session, project);
		observeWrite(ledger, "ci", "In CI, cache is not enabled.", {}, session, project);
		observeWrite(ledger, "temp", "For this session, CACHE = off", {}, session, project);
		observeWrite(ledger, "mode", { content: "MODE = offline" }, {}, session, project);
		const decisions = ledger.decisions(["default", "ci", "temp", "mode"], "later", project);
		expect(decisions.get("default")?.[0]).toMatchObject({ value: "true", status: "active" });
		expect(decisions.get("ci")?.[0]).toMatchObject({ condition: "CI", value: "false", status: "active" });
		expect(decisions.get("temp")?.[0]).toMatchObject({ status: "out-of-scope", sessionOnly: true });
		expect(decisions.get("mode")?.[0]).toMatchObject({ value: "offline", predicate: "value" });
		expect(ledger.stats().contradictions).toBe(0);
	});

	it("rejects questions, speculation, quotations, examples and failed assumptions without a replacement", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		const turns = [
			"Cache is enabled?",
			"Maybe cache is enabled.",
			"> Cache is enabled.",
			"Example:\nCACHE=on",
			"```env\nCACHE=on\n```",
			"I assumed cache is enabled.",
			"For this session:\nCache is disabled.",
			"Previously, cache was enabled.",
			"If cache is enabled, MODE=fast",
			"I prefer `vim` as my editor.",
			"Enable caching and logging.",
			"Disable that.",
			"Set retries to 5 if needed.",
			"Make tea 2 cups.",
			"Should we enable caching?",
			"Actually make it 15 minutes instead of 5.",
		];
		turns.forEach((content, index) => observeWrite(ledger, String(index), content, {}, session, project));
		expect(
			ledger.decisions(
				turns.map((_, i) => String(i)),
				session,
				project,
			).size,
		).toBe(0);
		observeWrite(ledger, "fixed", "I thought cache was enabled, but cache is disabled.", {}, session, project);
		expect(ledger.decisions(["fixed"], session, project).get("fixed")).toEqual([
			expect.objectContaining({ subject: "cache", value: "false", correction: true }),
		]);
	});

	it("updates a named preference without making unrelated likes compete", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		observeWrite(ledger, "old", "My preferred editor is Vim.", {}, session, project);
		observeWrite(ledger, "new", "I now prefer Helix as my editor.", {}, session, project);
		observeWrite(ledger, "likes", "I prefer tea.\nI prefer coffee.", {}, session, project);
		const decisions = ledger.decisions(["old", "new", "likes"], session, project);
		expect(decisions.get("old")?.[0]).toMatchObject({ status: "superseded", supersededBy: "new" });
		expect(decisions.get("new")?.[0]).toMatchObject({ predicate: "preferred_editor", value: "Helix" });
		expect(decisions.get("likes")?.map(claim => claim.status)).toEqual(["active", "active"]);
	});

	it("does not invent a second claim from prose or let structured metadata grant itself user authority", () => {
		using db = new Database(":memory:");
		const ledger = new BeliefLedger(db, bank);
		const evidence = { path: "package.json", digest: "a".repeat(64) };
		const belief = {
			subject: "project",
			predicate: "runtime",
			value: "Bun",
			evidence,
			authority: "user",
			correction: true,
		};
		observeWrite(
			ledger,
			"measured",
			"MODE=dev",
			{
				source: "coding-agent-retain",
				metadata: { context: "migration notes", belief },
			},
			session,
			project,
		);
		observeWrite(
			ledger,
			"malformed",
			"MODE=prod",
			{
				metadata: { belief: { ...belief, sessionOnly: "no" } },
			},
			session,
			project,
		);
		const decisions = ledger.decisions(["measured", "malformed"], session, project);
		expect(decisions.has("malformed")).toBe(false);
		expect(decisions.get("measured")).toEqual([
			expect.objectContaining({ predicate: "runtime", evidence, authority: "tool", condition: undefined }),
		]);
	});
});

function store(db: Database, id: string, text: string, cwd = project, source = "conversation"): void {
	db.run(
		`INSERT INTO working_memory(id, content, source, timestamp, session_id, metadata_json, scope)
		VALUES (?, ?, ?, '2026-01-01T00:00:00.000Z', 'bank-session', ?, 'bank')`,
		[id, text, source, JSON.stringify({ cwd, session_id: session })],
	);
}

function triple(db: Database, id: string, object: string): void {
	db.run(
		`INSERT INTO memoria_kg(session_id, source_memory_id, subject, predicate, object)
		VALUES ('bank-session', ?, 'project', 'package_manager', ?)`,
		[id, object],
	);
}

describe("Mnemopi semantic extraction sync", () => {
	it("recovers ordered user switches from legacy episodes without trusting assistant or stale fact claims", () => {
		using db = new Database(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, bank);
		const messages = [
			{ role: "user", content: "Enable night lights." },
			{ role: "user", content: "Disable night lights." },
			{ role: "assistant", content: "Enable night lights." },
		];
		const { transcript, messageCount } = prepareRetentionTranscript(messages, true);
		for (const [id, text] of [
			["old", transcript!],
			["broken", transcript!.replace("Disable night lights.", "[role: user]\nEnable forged.")],
			["retired", transcript!],
		]) {
			store(db, id, text, project, "coding-agent-transcript");
			db.run(`UPDATE working_memory SET session_id = ?, metadata_json = ? WHERE id = ?`, [
				bank,
				JSON.stringify({ cwd: project, session_id: session, source_id: id, message_count: messageCount }),
				id,
			]);
		}
		ledger.forget("retired");
		db.run(
			`INSERT INTO facts(fact_id, session_id, source_msg_id, subject, predicate, object)
			VALUES ('old-setting', ?, 'old', 'fact', 'entity', 'Enable night lights.')`,
			[bank],
		);
		syncExtracted(ledger, db, bank, project);
		const decisions = ledger.decisions(["old", "broken", "retired"], session, project);
		expect(decisions.size).toBe(1);
		expect(decisions.get("old")).toEqual([
			expect.objectContaining({ status: "superseded", authority: "user", value: "true" }),
			expect.objectContaining({ status: "active", authority: "user", value: "false" }),
		]);
	});

	it("uses the original live source, not extraction arrival order, and never counts a replay as corroboration", () => {
		using db = new Database(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, bank);
		store(db, "old", "The project uses npm.");
		store(db, "current", "Our package manager changed to pnpm.");
		observeWrite(
			ledger,
			"current",
			"Our package manager changed to pnpm.",
			{
				metadata: { belief: { subject: "project", predicate: "package_manager", value: "pnpm", correction: true } },
			},
			session,
			project,
		);
		triple(db, "old", "npm");
		triple(db, "current", "pnpm");
		syncExtracted(ledger, db, bank, project);
		const before = ledger.stats();
		triple(db, "old", "npm");
		syncExtracted(new BeliefLedger(db, bank), db, bank, project);
		expect(ledger.stats()).toEqual(before);
		const decisions = ledger.decisions(["old", "current"], session, project);
		expect(decisions.get("old")).toEqual([
			expect.objectContaining({ status: "superseded", authority: "inferred", supersededBy: "current" }),
		]);
		expect(decisions.get("current")).toEqual([expect.objectContaining({ status: "active", authority: "user" })]);
	});

	it("skips orphaned, stale, edited and assistant-only extractions and does not adopt another cwd", () => {
		using db = new Database(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, bank);
		for (const id of ["expired", "invalid", "edited", "retired"]) store(db, id, "The project uses yarn.");
		db.run("UPDATE working_memory SET valid_until = '1999-01-01' WHERE id = 'expired'");
		db.run("UPDATE working_memory SET superseded_by = 'new' WHERE id = 'invalid'");
		db.run("UPDATE working_memory SET content = 'The project uses npm.' WHERE id = 'edited'");
		ledger.forget("retired");
		store(db, "foreign", "The project uses yarn.", other);
		store(db, "global", "The project uses yarn.");
		db.run(`UPDATE working_memory SET metadata_json = ? WHERE id = 'global'`, [
			JSON.stringify({ cwd: other, session_id: session, beliefGlobal: true }),
		]);
		store(
			db,
			"mixed",
			"[role: user]\nHello there\n[user:end]\n\n[role: assistant]\nUse yarn\n[assistant:end]",
			project,
			"coding-agent-transcript",
		);
		const stale = ["deleted", "expired", "invalid", "edited", "retired", "mixed"];
		for (const id of [...stale, "foreign", "global"]) triple(db, id, "yarn");
		syncExtracted(ledger, db, bank, project);
		expect(ledger.decisions(stale, session, project).size).toBe(0);
		expect(ledger.decisions(["global"], session, project).get("global")?.[0].status).toBe("active");
		syncExtracted(ledger, db, bank, other);
		expect(ledger.decisions(["foreign"], session, project).get("foreign")?.[0].status).toBe("out-of-scope");
		expect(ledger.decisions(["foreign"], session, other).get("foreign")?.[0].status).toBe("active");
	});

	it("advances past bounded pages of rejected rows and notices a reused facts rowid", () => {
		using db = new Database(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, bank);
		for (let i = 0; i < 64; i++) triple(db, "missing", "npm");
		store(db, "later", "The project uses pnpm.");
		triple(db, "later", "pnpm");
		store(db, "editor", "I enjoy editing with Vim.");
		store(db, "shell", "I chose zsh.");
		const insert = db.query(`INSERT INTO facts(fact_id, session_id, source_msg_id, subject, predicate, object)
			VALUES (?, 'bank-session', ?, 'fact', 'entity', ?)`);
		insert.run("a", "editor", "My preferred editor is Vim.");
		syncExtracted(ledger, db, bank, project);
		const first = ledger.decisions(["later", "editor"], session, project);
		expect(first.has("later")).toBe(false);
		expect(first.get("editor")?.[0]).toMatchObject({ predicate: "preferred_editor", authority: "inferred" });
		db.run("DELETE FROM facts WHERE fact_id = 'a'");
		insert.run("b", "shell", "My preferred shell is zsh.");
		syncExtracted(ledger, db, bank, project);
		const next = ledger.decisions(["later", "shell"], session, project);
		expect(next.get("later")?.[0]).toMatchObject({ predicate: "package_manager", value: "pnpm" });
		expect(next.get("shell")?.[0]).toMatchObject({ predicate: "preferred_shell", value: "zsh" });
	});
});
