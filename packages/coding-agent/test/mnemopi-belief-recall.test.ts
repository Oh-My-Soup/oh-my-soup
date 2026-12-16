import { Database } from "bun:sqlite";
import { describe, expect, it } from "bun:test";
import { projectBeliefs } from "@oh-my-soup/pi-coding-agent/mnemopi/belief-recall";
import { clipRecallContent, initBeam, type RecallResult } from "@oh-my-soup/pi-mnemopi";
import { type BeliefClaim, BeliefLedger, type BeliefMode } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { TempDir } from "@oh-my-soup/pi-utils";

const bank = "test-bank";
const sessionId = "current-session";
const previous = { subject: "API", predicate: "version", value: "v1", cardinality: "state" } satisfies BeliefClaim;
const current = { ...previous, value: "v2", correction: true };
const independent = { subject: "API", predicate: "uses", value: "SQLite" };

function fixture(db: Database, project = "project") {
	initBeam(db);
	const ledger = new BeliefLedger(db, bank);
	function remember(id: string, content: string, ...claims: BeliefClaim[]): RecallResult {
		db.run("INSERT INTO working_memory(id, session_id, content, scope) VALUES (?, ?, ?, 'session')", [
			id,
			bank,
			content,
		]);
		for (const claim of claims) ledger.observe({ ...claim, sourceId: id, authority: "user", sessionId, project });
		return { id, content };
	}
	function episode(id: string, content: string, ...sources: RecallResult[]): RecallResult {
		db.run("INSERT INTO episodic_memory(id, session_id, content, summary_of) VALUES (?, ?, ?, ?)", [
			id,
			bank,
			content,
			sources.map(source => source.id).join(","),
		]);
		return { id, content };
	}
	function fact(id: string, content: string, source: RecallResult): RecallResult {
		db.run(
			"INSERT INTO facts(fact_id, session_id, subject, predicate, object, source_msg_id) VALUES (?, ?, 'API', 'is', ?, ?)",
			[id, bank, content, source.id],
		);
		return { id, content };
	}
	async function recall(rows: RecallResult[], mode: BeliefMode = "active", access?: null) {
		const counts = { stale: 0, suppressed: 0, disputedHits: 0 };
		const hits = await projectBeliefs(ledger, db, rows, sessionId, project, mode, counts, access, clipRecallContent);
		return { hits, counts };
	}
	return { remember, episode, fact, recall };
}

describe("Mnemopi belief projection", () => {
	it("redirects even an isolated old fact, summary or summary-derived fact to the clipped current source", async () => {
		using db = new Database(":memory:");
		const { remember, episode, fact, recall } = fixture(db);
		const old = remember("old", "API v1", previous);
		const summary = episode("summary", "Old API v1 summary", old);
		const candidates = [old, fact("direct", "v1", old), summary, fact("derived", "v1", summary)];
		const replacement = remember("new", `API v2 ${"detail ".repeat(100)}`, current);
		for (const row of candidates) {
			const { hits } = await recall([{ ...row, score: 0.91 }]);
			expect(hits).toHaveLength(1);
			expect(hits[0]).toMatchObject({
				id: replacement.id,
				content: clipRecallContent(replacement.content).content,
				truncated: true,
				full_length: replacement.content.length,
				score: 0.91,
			});
		}
		const { hits } = await recall([
			{ ...replacement, score: 0.1 },
			{ ...summary, score: 0.9 },
		]);
		expect(hits.map(hit => [hit.id, hit.score])).toEqual([[replacement.id, 0.9]]);
	});

	it("counts only the retired source regardless of search order or which row scores higher", async () => {
		using db = new Database(":memory:");
		const { remember, recall } = fixture(db);
		const old = remember("old", "API v1", previous);
		const winner = remember("new", "API v2", current);
		const other = { ...remember("other", "SQLite", independent), score: 0.5 };
		for (const [oldScore, newScore] of [
			[0.9, 0.1],
			[0.1, 0.9],
			[0.9, 0.9],
		] as const) {
			const a = { ...old, score: oldScore };
			const b = { ...winner, score: newScore };
			for (const rows of [
				[a, other, b],
				[b, other, a],
			]) {
				const active = await recall(rows);
				const shadow = await recall(rows, "shadow");
				expect(active.counts).toEqual({ stale: 0, suppressed: 1, disputedHits: 0 });
				expect(shadow.counts).toEqual(active.counts);
				expect(shadow.hits).toEqual(rows);
				expect(active.hits.map(hit => [hit.id, hit.score])).toEqual([
					["new", 0.9],
					["other", 0.5],
				]);
			}
		}
	});

	it("renders only the user claim from a mixed replacement and keeps the original by id", async () => {
		using db = new Database(":memory:");
		const { remember, episode, fact, recall } = fixture(db);
		const old = remember("old", "API v1", previous);
		const text =
			"[role: user]\nCorrection: API version is v2, not v1.\n[user:end]\n\n" +
			"[role: assistant]\nCorrection: API version is v3.\n[assistant:end]";
		const winner = remember("new", text, current);
		db.run("UPDATE working_memory SET source = 'coding-agent-transcript' WHERE id = ?", [winner.id]);
		const summary = episode("summary", "API v3", winner);
		const derived = fact("fact", "v3", summary);
		for (const rows of [[old], [winner, old], [old, winner], [summary], [derived]]) {
			const { hits } = await recall(rows);
			expect(hits.map(hit => hit.content)).toEqual(["API version: v2"]);
			if (rows.includes(old)) expect(hits[0]?.id).toBe(winner.id);
		}
		expect(db.query("SELECT content FROM working_memory WHERE id = ?").get(winner.id)).toEqual({ content: text });
	});

	it("preserves a matched fact instead of substituting an unrelated claim from its transcript", async () => {
		using db = new Database(":memory:");
		const { remember, fact, recall } = fixture(db);
		const source = remember("batch", "Use reward prediction error. API uses SQLite.", independent);
		db.run("UPDATE working_memory SET source = 'coding-agent-transcript' WHERE id = ?", [source.id]);
		const learning = fact("learning", "Use reward prediction error", source);
		expect((await recall([source, learning])).hits.find(hit => hit.id === learning.id)?.content).toBe(
			"Use reward prediction error",
		);
	});

	it("keeps visible conditions verbatim but restores missing and clipped qualifiers", async () => {
		using db = new Database(":memory:");
		const { remember, recall } = fixture(db);
		const preference = { subject: "user", predicate: "prefers", value: "dark mode", condition: "their editor" };
		const visible = remember("visible", "the user prefers dark mode in their editor", preference);
		const missing = remember("missing", "the user prefers dark mode", preference);
		const long = remember("long", `${"detail ".repeat(100)}${visible.content}`, preference);
		expect((await recall([visible])).hits[0]).toBe(visible);
		for (const row of [missing, long]) {
			expect((await recall([row])).hits[0]?.content).toBe("user prefers: dark mode (their editor)");
		}
		const mixed = remember("mixed", `${visible.content}; API v1`, preference, previous);
		remember("new", "API v2", current);
		const { hits } = await recall([mixed]);
		expect(hits.find(hit => hit.id === mixed.id)?.content).toBe("user prefers: dark mode (their editor)");
	});

	it("keeps independent claims without leaking retired text or metadata from mixed hits", async () => {
		using db = new Database(":memory:");
		const { remember, episode, fact, recall } = fixture(db);
		const old = remember("mixed", "API v1 uses SQLite", previous, independent);
		const summary = episode("summary", "SQLite was chosen for API v1", old);
		const related = fact("related", "SQLite", summary);
		remember("new", "Now API v2", current);
		const local = remember("local", "Only this session", { ...independent, value: "Local", sessionOnly: true });
		const combined = episode("combined", "API v1 uses SQLite and Local", old, local);
		const projected = await recall([fact("combined-fact", "API v1 and Local", combined)]);
		expect(projected.hits.find(hit => hit.id === local.id)?.content).toContain("Local");
		expect(projected.hits.find(hit => hit.id === old.id)?.content).toContain("SQLite");
		expect(JSON.stringify(projected.hits)).not.toContain("v1");
		for (const row of [old, summary, fact("derived", "API v1 uses SQLite", summary)]) {
			const { hits } = await recall([{ ...row, metadata_json: '{"version":"v1"}', embed_text: old.content }]);
			expect(JSON.stringify(hits)).not.toContain("v1");
			expect(hits.find(hit => hit.id === old.id)?.content).toContain("SQLite");
			expect(hits[0]).toMatchObject({ id: "new", content: "Now API v2" });
		}
		expect((await recall([related])).hits).toEqual([related]);
	});

	it("labels unresolved alternatives separately and deduplicates confirmations only in the same condition", async () => {
		using db = new Database(":memory:");
		const { remember, recall } = fixture(db);
		const preference = {
			subject: "user",
			predicate: "preferred_editor",
			value: "Kakoune",
			cardinality: "single",
		} satisfies BeliefClaim;
		const rows = [
			remember("first", "Kakoune", preference),
			remember("repeat", "Kakoune confirmed", preference),
			remember("conflict", "Helix", { ...preference, value: "Helix" }),
			remember("conditional", "On servers", { ...preference, condition: "over SSH" }),
		];
		const active = await recall(rows);
		const shadow = await recall(rows, "shadow");
		expect(shadow.counts).toEqual(active.counts);
		expect(shadow.counts).toMatchObject({ suppressed: 1, disputedHits: 3 });
		expect(shadow.hits.map(hit => hit.content)).toEqual(["Kakoune", "Kakoune confirmed", "Helix", "On servers"]);
		expect(active.hits.map(hit => hit.content)).toEqual([
			expect.stringMatching(/disputed.*Kakoune/i),
			expect.stringMatching(/disputed.*Helix/i),
			expect.stringMatching(/Kakoune.*over SSH/),
		]);
	});

	it("never reintroduces edited, invalidated, expired or foreign-bank evidence via a derivative", async () => {
		using db = new Database(":memory:");
		const { remember, episode, fact, recall } = fixture(db);
		const old = remember("old", "API v1", previous);
		const summary = episode("episode", "API v1 summary", old);
		const derived = fact("derived", "v1", summary);
		const replacement = remember("new", "API v2", current);
		db.run("UPDATE working_memory SET session_id = 'foreign' WHERE id = ?", [replacement.id]);
		expect((await recall([derived, replacement])).hits).toEqual([]);
		db.run("UPDATE working_memory SET session_id = ?, valid_until = '2000-01-01' WHERE id = ?", [
			bank,
			replacement.id,
		]);
		expect((await recall([derived, replacement])).hits).toEqual([]);
		db.run("UPDATE working_memory SET content = 'Edited' WHERE id = ?", [old.id]);
		expect((await recall([summary, derived])).hits).toEqual([]);
		const standalone = episode("other", "Other summary");
		const child = fact("child", "Independent", standalone);
		expect((await recall([child])).hits).toEqual([child]);
		db.run("UPDATE episodic_memory SET superseded_by = 'retired' WHERE id = ?", [standalone.id]);
		expect((await recall([child])).hits).toEqual([]);
	});

	it("checks evidence again for replacements, including remote read denial, without changing shadow results", async () => {
		using dir = TempDir.createSync("@belief-evidence-");
		using db = new Database(":memory:");
		const { remember, episode, fact, recall } = fixture(db, dir.path());
		const old = remember("old", "API v1", previous);
		const hit = fact("fact", "v1", episode("episode", "API v1", old));
		const path = "version.txt";
		await Bun.write(dir.join(path), "v2");
		remember("new", "API v2", { ...current, evidence: { path, digest: Bun.SHA256.hash("v2", "hex") } });
		expect((await recall([hit])).hits[0]?.id).toBe("new");
		expect((await recall([hit], "active", null)).hits).toEqual([]);
		await Bun.write(dir.join(path), "v3");
		const active = await recall([hit]);
		expect(active.hits).toEqual([]);
		expect(active.counts).toMatchObject({ stale: 1, suppressed: 1 });
		const shadow = await recall([hit], "shadow");
		expect(shadow.counts).toEqual(active.counts);
		expect(shadow.hits[0]).toBe(hit);
		expect(hit.content).toBe("v1");
	});
});
