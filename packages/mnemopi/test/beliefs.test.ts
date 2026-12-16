import type { Database } from "bun:sqlite";
import { describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { initBeam } from "@oh-my-soup/pi-mnemopi/core/beam/schema";
import { BeliefLedger, type BeliefObservation } from "@oh-my-soup/pi-mnemopi/core/beliefs";
import { openDatabase } from "@oh-my-soup/pi-mnemopi/db";

function node(sourceId: string, value: string, fields: Partial<BeliefObservation> = {}): BeliefObservation {
	return {
		sourceId,
		subject: "Node",
		predicate: "version",
		cardinality: "state",
		value,
		sessionId: "a",
		project: "/soup",
		authority: "user",
		...fields,
	};
}

function decision(ledger: BeliefLedger, id: string, session = "a", project = "/soup") {
	const row = ledger.decisions([id], session, project).get(id)?.[0];
	if (!row) throw new Error(`Expected a decision for ${id}`);
	return row;
}

function store(db: Database, id: string, content: string): string {
	db.run("INSERT INTO working_memory(id, content, timestamp) VALUES (?, ?, '2026-01-01T00:00:00Z')", [id, content]);
	return Bun.SHA256.hash(content, "hex");
}

function candidate(ledger: BeliefLedger, id: string) {
	const prior = ledger.candidates("a", "/soup", "", 20).find(row => row.sourceId === id);
	if (!prior) throw new Error(`Expected a candidate for ${id}`);
	return prior;
}

describe("belief ledger", () => {
	test("an independent confirmation raises confidence, not a replay or extraction of the same source", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "shared");
		ledger.observe(node("statement", "18"));
		const initial = decision(ledger, "statement").confidence;
		ledger.observe(node("statement", "18", { subject: " node ", predicate: "VERSION" }));
		ledger.observe(node("statement", "18", { authority: "inferred" }));
		ledger.observe(node("statement", "16", { authority: "inferred" }));
		expect(decision(ledger, "statement").confidence).toBe(initial);
		expect(ledger.stats()).toMatchObject({ active: 1, confirmations: 0, contradictions: 0 });

		ledger.observe(node("confirmation", "18", { sessionId: "b" }));
		const reinforced = decision(ledger, "statement").confidence;
		expect(reinforced).toBeGreaterThan(initial);
		expect(decision(ledger, "confirmation").confidence).toBe(reinforced);
		ledger.observe(node("correction", "20", { correction: true }));
		expect(decision(ledger, "correction").surprise).toBeCloseTo(reinforced);
		expect(decision(ledger, "statement")).toMatchObject({ status: "superseded", supersededBy: "correction" });
		expect(decision(ledger, "confirmation").supersededBy).toBe("correction");
		expect(ledger.stats()).toEqual({
			active: 1,
			disputed: 0,
			superseded: 2,
			confirmations: 1,
			contradictions: 1,
			maxSurprise: reinforced,
		});
	});

	test("repeated weak reports do not undo a correction; a new correction can restore an earlier value", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		ledger.observe(node("original", "18"));
		ledger.observe(node("actually", "20", { correction: true }));
		for (let i = 0; i < 12; i++) {
			const weak = node(`stale-${i}`, "18", { authority: i % 2 ? "inferred" : "tool", correction: true });
			ledger.observe(weak);
			ledger.observe(weak);
			expect(decision(ledger, weak.sourceId).supersededBy).toBe("actually");
		}
		expect(ledger.stats()).toMatchObject({ active: 1, superseded: 13, contradictions: 13, confirmations: 0 });
		expect(decision(ledger, "stale-0").surprise).toBeLessThan(decision(ledger, "actually").surprise);
		ledger.observe(node("back", "18", { correction: true }));
		expect(decision(ledger, "back").status).toBe("active");
		expect(decision(ledger, "actually").supersededBy).toBe("back");
		expect(decision(ledger, "original").supersededBy).toBe("back");
		ledger.forget("back");
		expect(decision(ledger, "original").status).toBe("superseded");
		expect(decision(ledger, "actually").supersededBy).toBeUndefined();
		expect(ledger.stats().active).toBe(0);
	});

	test("ambiguous conflicts stay disputed, unlike a mutable assignment or an explicit correction", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		ledger.observe(node("old", "18"));
		ledger.observe(node("new", "20"));
		expect(decision(ledger, "old").supersededBy).toBe("new");
		ledger.observe(node("unconfirmed", "22", { authority: "tool", correction: true }));
		expect(decision(ledger, "unconfirmed").status).toBe("disputed");
		expect(decision(ledger, "new").status).toBe("disputed");
		const preference = { subject: "user", predicate: "preferred editor", cardinality: "single" } as const;
		ledger.observe(node("first", "vim", preference));
		ledger.observe(node("second", "emacs", { ...preference, predicate: "preferred-editor" }));
		expect(ledger.stats().disputed).toBe(4);
		ledger.observe(node("clarified", "vim", { ...preference, correction: true }));
		expect(decision(ledger, "first").status).toBe("active");
		expect(decision(ledger, "second").supersededBy).toBe("clarified");
		expect(ledger.stats().disputed).toBe(2);
	});

	test("tool corrections revise tool state; repeated file reads are not independent measurements", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		ledger.observe(node("guess", "16", { authority: "tool" }));
		ledger.observe(node("fix", "18", { authority: "tool", correction: true }));
		expect(decision(ledger, "guess").supersededBy).toBe("fix");
		const file = { path: "runtime.conf", digest: Bun.SHA256.hash("20", "hex") };
		const measured = node("read", "20", { subject: "runtime", authority: "tool", evidence: file });
		ledger.observe(measured);
		const prior = decision(ledger, "read").confidence;
		ledger.observe({ ...measured, sourceId: "read-again" });
		expect(decision(ledger, "read-again").confidence).toBe(prior);
		expect(ledger.stats().confirmations).toBe(0);
		ledger.observe({
			...measured,
			sourceId: "updated",
			value: "22",
			evidence: { ...file, digest: Bun.SHA256.hash("22", "hex") },
		});
		expect(decision(ledger, "read").supersededBy).toBe("updated");
		expect(decision(ledger, "updated").evidence?.path).toBe(file.path);
	});

	test("different readings of the same revision do not prove a transition", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		const evidence = { path: "palette", digest: Bun.SHA256.hash("amber or blue", "hex") };
		const field = { predicate: "horizon tint", authority: "tool", evidence } as const;
		ledger.observe(node("first", "amber", field));
		ledger.observe(node("second", "blue", field));
		ledger.observe(node("again", "blue", field));
		expect(ledger.stats()).toMatchObject({ disputed: 3, confirmations: 0, superseded: 0 });
		ledger.observe(node("clarified", "amber", { ...field, correction: true }));
		expect(decision(ledger, "second").supersededBy).toBe("clarified");
		expect(decision(ledger, "again").supersededBy).toBe("clarified");
	});

	test("revalidating a retained source refreshes its evidence without another vote or weaker authority", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		db.run("INSERT INTO working_memory(id, content) VALUES ('retained', 'We use Node 20')");
		const ledger = new BeliefLedger(db, "work");
		const first = { path: "runtime.conf", digest: Bun.SHA256.hash("20", "hex") };
		const fresh = { ...first, digest: Bun.SHA256.hash("20\n", "hex") };
		const measured = node("retained", "20", { authority: "tool", evidence: first, correction: true });
		ledger.observe(measured);
		const confidence = decision(ledger, "retained").confidence;
		ledger.observe({ ...measured, evidence: fresh, correction: false });
		ledger.observe({ ...measured, authority: "inferred" });
		expect(decision(ledger, "retained")).toMatchObject({
			evidence: fresh,
			authority: "tool",
			correction: true,
			confidence,
		});
		ledger.observe({ ...measured, authority: "user", evidence: fresh });
		ledger.observe(measured);
		expect(decision(ledger, "retained")).toMatchObject({ authority: "user", evidence: fresh });
		expect(ledger.stats()).toMatchObject({ active: 1, confirmations: 0, contradictions: 0 });
	});

	test("toolchain corrections and port changes replace only the matching condition", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		for (const [predicate, old, next] of [
			["toolchain", "gcc", "clang"],
			["port", "8000", "8080"],
		] as const) {
			const fields = { predicate, condition: "in CI" };
			ledger.observe(node(`${predicate}-default`, old, { predicate }));
			ledger.observe(node(`${predicate}-old`, old, fields));
			ledger.observe(node(`${predicate}-new`, next, { ...fields, correction: predicate === "toolchain" }));
			expect(decision(ledger, `${predicate}-old`).supersededBy).toBe(`${predicate}-new`);
			expect(decision(ledger, `${predicate}-new`).status).toBe("active");
			expect(decision(ledger, `${predicate}-default`).status).toBe("active");
		}
		expect(ledger.stats()).toMatchObject({ active: 4, superseded: 2, contradictions: 2 });
	});

	test("explicit collections coexist even when labelled corrections", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		for (const predicate of ["uses", "has", "depends_on", "is", "prefers", "supported_runtime"]) {
			ledger.observe(node("old", "bun", { predicate, cardinality: "many" }));
			ledger.observe(node("new", "node", { predicate, cardinality: "many", correction: true }));
		}
		expect(ledger.decisions(["old", "new", "old"], "a", "/soup").get("old")).toHaveLength(6);
		expect(ledger.stats()).toMatchObject({ active: 12, disputed: 0, superseded: 0, contradictions: 0 });
		ledger.observe(node("echo", "bun", { predicate: "uses", cardinality: undefined, authority: "inferred" }));
		expect(decision(ledger, "echo").cardinality).toBe("many");
		expect(ledger.stats().confirmations).toBe(1);
	});

	test("untyped slots coexist until an explicit correction identifies one unambiguous value", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "work");
		const fields = { predicate: "migration heading", cardinality: undefined };
		ledger.observe(node("north", "N", fields));
		ledger.observe(node("east", "E", fields));
		ledger.observe(node("unknown", "S", { ...fields, correction: true }));
		expect(ledger.stats()).toMatchObject({ active: 3, disputed: 0, superseded: 0 });

		const measured = { ...fields, authority: "tool", condition: "at dusk" } as const;
		ledger.observe(node("before", "N", measured));
		ledger.observe(node("after", "S", { ...measured, correction: true }));
		expect(decision(ledger, "before").supersededBy).toBe("after");
		ledger.observe(node("late", "N", { ...measured, authority: "inferred" }));
		expect(decision(ledger, "late").supersededBy).toBe("after");
		ledger.observe(node("again", "S", { ...measured, authority: "inferred" }));
		expect(ledger.stats().confirmations).toBe(1);
	});

	test("banks, projects, temporal conditions, and session exceptions occupy separate slots", () => {
		using db = openDatabase(":memory:");
		const ledger = new BeliefLedger(db, "shared");
		const other = new BeliefLedger(db, "other");
		other.observe(node("default", "14"));
		ledger.observe(node("default", "16"));
		ledger.observe(node("ci", "18", { condition: "during CI" }));
		ledger.observe(node("prod", "20", { condition: "in production" }));
		ledger.observe(node("temporary", "22", { sessionOnly: true, correction: true }));
		ledger.observe(node("another", "24", { sessionOnly: true, sessionId: "b" }));
		ledger.observe(node("project", "26", { project: "/stew" }));
		ledger.observe(node("global", "28", { project: "" }));
		expect(ledger.stats()).toMatchObject({ active: 7, contradictions: 0 });
		expect(decision(ledger, "temporary", "b").status).toBe("out-of-scope");
		expect(decision(ledger, "another", "b").status).toBe("active");
		expect(decision(ledger, "project").status).toBe("out-of-scope");
		expect(decision(ledger, "global", "b", "/stew").status).toBe("active");
		ledger.observe(node("ci-fix", "20", { condition: "DURING   ci", correction: true }));
		expect(decision(ledger, "ci").supersededBy).toBe("ci-fix");
		expect(decision(ledger, "default").status).toBe("active");
		ledger.forget("default");
		expect(decision(other, "default").value).toBe("14");
		expect(other.isRetiredSource("default")).toBe(false);
	});

	test("edited, expired, invalidated and deleted sources leave no live votes or replayable inferences", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		const ids = ["edited", "expired", "invalidated", "deleted"];
		for (const id of ids) {
			db.run("INSERT INTO working_memory(id, content) VALUES (?, 'We use Node 18')", [id]);
			ledger.observe(node(id, "18"));
		}
		db.run("UPDATE working_memory SET content = 'We use Node 20' WHERE id = 'edited'");
		db.run("UPDATE working_memory SET valid_until = '2020-01-01T00:00:00Z' WHERE id = 'expired'");
		db.run("UPDATE working_memory SET superseded_by = 'replacement' WHERE id = 'invalidated'");
		db.run("DELETE FROM working_memory WHERE id = 'deleted'");
		const reopened = new BeliefLedger(db, "work");
		expect(reopened.decisions(ids, "a", "/soup").size).toBe(0);
		for (const id of ids) {
			expect(reopened.isRetiredSource(id)).toBe(true);
			reopened.observe(node(id, "18", { authority: "inferred" }));
		}
		expect(reopened.stats().active).toBe(0);
		reopened.observe(node("edited", "20"));
		expect(decision(reopened, "edited").value).toBe("20");
		expect(reopened.isRetiredSource("edited")).toBe(true);
	});

	test("a connection without a ledger purges only deleted or replaced sources and blocks delayed extraction", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "mnemopi-beliefs-"));
		const file = path.join(dir, "work.sqlite");
		try {
			{
				using db = openDatabase(file);
				initBeam(db);
				expect(db.query("SELECT name FROM sqlite_master WHERE name GLOB 'belief_*'").all()).toEqual([]);
				const ledger = new BeliefLedger(db, "work");
				for (const id of ["deleted", "edited", "kept"]) {
					db.run("INSERT INTO working_memory(id, content) VALUES (?, 'We use Node 18')", [id]);
					ledger.observe(node(id, "18"));
				}
				ledger.observe(node("edited", "8080", { predicate: "port" }));
			}
			using db = openDatabase(file);
			db.run("DELETE FROM working_memory WHERE id = 'deleted'");
			db.run("UPDATE working_memory SET content = 'We use Node 20' WHERE id = 'edited'");
			db.run("UPDATE working_memory SET content = content, importance = 1 WHERE id = 'kept'");
			// Inspect SQL before any reopen or read can reconcile stale observations.
			expect(db.query("SELECT sourceId FROM belief_observations").all()).toEqual([{ sourceId: "kept" }]);
			expect(
				db.query("SELECT sourceId FROM belief_retired_sources WHERE bank = 'work' ORDER BY sourceId").all(),
			).toEqual([{ sourceId: "deleted" }, { sourceId: "edited" }]);
			db.run("INSERT INTO working_memory(id, content) VALUES ('deleted', 'Reused id')");
			const ledger = new BeliefLedger(db, "work");
			for (const id of ["deleted", "edited"]) ledger.observe(node(id, "18", { authority: "inferred" }));
			expect(ledger.decisions(["deleted", "edited"], "a", "/soup").size).toBe(0);
			expect(decision(ledger, "kept").status).toBe("active");
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("two connections order delayed extraction by source time and preserve decisions across restart and rollback", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "mnemopi-beliefs-"));
		const file = path.join(dir, "work.sqlite");
		try {
			{
				using db = openDatabase(file);
				initBeam(db);
				db.exec(`INSERT INTO working_memory(id, content, timestamp) VALUES
					('new', 'We now use Node 20', '2025-02-01T00:00:00Z'),
					('old', 'We use Node 18', '2025-01-01T00:00:00Z')`);
				using second = openDatabase(file);
				const a = new BeliefLedger(db, "work");
				const b = new BeliefLedger(second, "work");
				a.observe(node("new", "20"));
				b.observe(node("old", "18", { authority: "inferred" }));
				a.observe(node("old", "18", { authority: "inferred" }));
				expect(decision(a, "old").supersededBy).toBe("new");
				expect(() =>
					db.transaction(() => {
						a.forget("new");
						throw new Error("cancel");
					})(),
				).toThrow("cancel");
				expect(decision(b, "new").status).toBe("active");
			}
			using db = openDatabase(file);
			const ledger = new BeliefLedger(db, "work");
			expect(ledger.stats()).toMatchObject({ active: 1, superseded: 1, contradictions: 1 });
			expect(decision(ledger, "old").supersededBy).toBe("new");
			expect(db.query("SELECT content, superseded_by FROM working_memory WHERE id = 'old'").get()).toEqual({
				content: "We use Node 18",
				superseded_by: null,
			});
			db.run("DELETE FROM working_memory WHERE id = 'new'");
			expect(decision(ledger, "old").supersededBy).toBeUndefined();
			expect(ledger.stats()).toMatchObject({ active: 0, superseded: 1 });
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("migrates pre-cardinality slots without guessing predicates or altering the source", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		store(db, "old", "Band is green");
		store(db, "other", "A list includes green");
		ledger.observe(node("old", "green", { predicate: "aurora band" }));
		ledger.observe(node("other", "green", { predicate: "pigment", cardinality: "many" }));
		const before = decision(ledger, "old");
		db.exec(`DROP INDEX belief_property;
			ALTER TABLE belief_observations DROP COLUMN cardinality;
			ALTER TABLE belief_observations DROP COLUMN sourceValue;`);
		const reopened = new BeliefLedger(db, "work");
		expect(decision(reopened, "old")).toEqual({ ...before, cardinality: "single" });
		expect(decision(reopened, "other").cardinality).toBe("many");
		store(db, "next", "Band is yellow");
		reopened.observe(node("next", "yellow", { predicate: "aurora band" }));
		expect(decision(reopened, "old").supersededBy).toBe("next");
		expect(db.query("SELECT content FROM working_memory WHERE id = 'old'").get()).toEqual({
			content: "Band is green",
		});
	});
});

describe("semantic belief reconciliation", () => {
	test("offers only live, non-self candidates inside the exact bank, project and session", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		const other = new BeliefLedger(db, "different");
		for (const id of ["old", "new", "a", "b", "global", "foreign", "self", "other", "dispute", "expired"]) {
			store(db, id, `Observation: ${id}`);
		}
		ledger.observe(node("old", "18"));
		ledger.observe(node("new", "20", { sessionId: "b" }));
		ledger.observe(node("a", "22", { sessionOnly: true }));
		ledger.observe(node("b", "24", { sessionOnly: true, sessionId: "b" }));
		ledger.observe(node("global", "26", { project: "" }));
		ledger.observe(node("foreign", "28", { project: "/elsewhere" }));
		ledger.observe(node("self", "30", { condition: "day" }));
		other.observe(node("other", "32"));
		ledger.observe(node("dispute", "34", { cardinality: "single" }));
		ledger.observe(node("expired", "36", { condition: "night" }));
		db.run("UPDATE working_memory SET valid_until = '2001-01-01' WHERE id = 'expired'");
		expect(ledger.candidates("a", "/soup", "self", 20).map(row => row.sourceId)).toEqual(["dispute", "a", "new"]);
		expect(ledger.candidates("a", "/soup", "self", 1).map(row => row.sourceId)).toEqual(["dispute"]);
		expect(ledger.candidates("a", "", "self", 1).map(row => row.sourceId)).toEqual(["global"]);
		expect(ledger.candidates("a", "/soup", "self", 0)).toEqual([]);
		expect(ledger.isRetiredSource("expired")).toBe(true);
	});

	test("one structural vote can confirm a paraphrase and be corrected through the original slot", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		const first = node("first", "vermilion", { subject: "aurora", predicate: "tint", cardinality: "single" });
		const hash = store(db, "first", "The aurora is vermilion");
		ledger.observeSemantic(first, hash, "new");
		const initial = decision(ledger, "first");
		const prior = candidate(ledger, "first");
		const alias = node("alias", "bright red", { subject: "lights", predicate: "sky colour" });
		const aliasHash = store(db, "alias", "Sky colour: bright red");
		ledger.observe(alias);
		ledger.observeSemantic(alias, aliasHash, "confirmation", prior);
		ledger.observe(alias);
		ledger.observeSemantic(alias, aliasHash, "confirmation", prior);
		expect(ledger.decisions(["alias"], "a", "/soup").get("alias")).toHaveLength(1);
		expect(decision(ledger, "alias")).toMatchObject({ slotKey: prior.slotKey, value: "vermilion" });
		expect(decision(ledger, "first").confidence).toBeGreaterThan(initial.confidence);
		expect(ledger.stats()).toMatchObject({ active: 2, confirmations: 1, contradictions: 0 });

		const next = node("next", "gold", { subject: "sky", predicate: "hue" });
		ledger.observeSemantic(next, store(db, "next", "Actually, it is gold"), "correction", prior);
		expect(decision(ledger, "next")).toMatchObject({ slotKey: prior.slotKey, correction: true, status: "active" });
		expect(decision(ledger, "first").supersededBy).toBe("next");
		expect(decision(ledger, "alias").supersededBy).toBe("next");
		const weak = node("weak", "tan", { authority: "inferred", correction: true });
		ledger.observeSemantic(weak, store(db, "weak", "Maybe tan"), "correction", candidate(ledger, "next"));
		expect(decision(ledger, "weak")).toMatchObject({ correction: false, supersededBy: "next" });
	});

	test("a judge can identify one untyped value without relabeling its siblings or a collection", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		const fields = { predicate: "channels", cardinality: undefined };
		for (const id of ["west", "east", "both"]) {
			store(db, id, `Received on ${id}`);
			ledger.observe(node(id, id, { ...fields, cardinality: id === "both" ? "many" : undefined }));
		}
		const west = candidate(ledger, "west");
		const swap = node("swap", "south", { predicate: "receiver feed" });
		ledger.observeSemantic(swap, store(db, "swap", "Switched to south"), "correction", west);
		expect(decision(ledger, "swap").slotKey).toBe(west.slotKey);
		expect(decision(ledger, "west").supersededBy).toBe("swap");
		expect(decision(ledger, "east").status).toBe("active");
		const repeat = node("repeat", "south", { ...fields, authority: "inferred" });
		store(db, "repeat", "The selected channel is south");
		ledger.observe(repeat);
		expect(decision(ledger, "repeat").slotKey).toBe(west.slotKey);
		expect(ledger.stats().confirmations).toBe(1);
		const more = node("more", "other", { predicate: "channels", cardinality: "state", correction: true });
		ledger.observeSemantic(more, store(db, "more", "Other too"), "correction", candidate(ledger, "both"));
		expect(decision(ledger, "both").status).toBe("active");
		expect(decision(ledger, "more")).toMatchObject({ cardinality: "many", correction: false, status: "active" });
	});

	test("new and contradiction results cannot silently replace a state or widen the scope", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		store(db, "first", "During testing use garnet");
		const first = node("first", "garnet", { predicate: "gem", condition: "during testing", sessionOnly: true });
		ledger.observe(first);
		const prior = candidate(ledger, "first");
		const next = { ...first, sourceId: "later", value: "topaz", correction: true };
		const hash = store(db, "later", "During testing use topaz");
		ledger.observeSemantic(next, hash, "new");
		for (const change of [{ project: "" }, { sessionOnly: false }, { sessionId: "b" }, { condition: "elsewhere" }]) {
			ledger.observeSemantic({ ...next, ...change }, hash, "correction", prior);
		}
		expect(ledger.stats()).toMatchObject({ active: 1, disputed: 0, superseded: 0 });
		ledger.observeSemantic({ ...next, condition: "DURING   testing" }, hash, "contradiction", prior);
		expect(decision(ledger, "later")).toMatchObject({ status: "disputed", correction: false });
		expect(ledger.stats()).toMatchObject({ disputed: 2, superseded: 0, contradictions: 1 });
	});

	test("equal source times use storage order, not the order in which model results arrive", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		const oldHash = store(db, "old", "Use indigo instead");
		store(db, "current", "Correction: use yellow");
		ledger.observe(node("current", "yellow", { correction: true, cardinality: "single" }));
		const prior = candidate(ledger, "current");
		ledger.observeSemantic(node("old", "indigo", { predicate: "paint" }), oldHash, "correction", prior);
		expect(decision(ledger, "old").supersededBy).toBe("current");
		expect(decision(ledger, "current").status).toBe("active");
	});

	test("a delayed semantic result upgrades an inferred source without adding a second vote", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		const hash = store(db, "one", "Our melody is a round");
		const claim = node("one", "round", { subject: "melody", predicate: "form", cardinality: "single" });
		ledger.observe({ ...claim, authority: "inferred", cardinality: undefined });
		ledger.observeSemantic(claim, hash, "new");
		ledger.observe({ ...claim, authority: "inferred", cardinality: undefined });
		expect(decision(ledger, "one")).toMatchObject({ authority: "user", cardinality: "single" });
		expect(ledger.stats()).toMatchObject({ active: 1, confirmations: 0 });
	});

	test("a changed evidence digest invalidates the candidate; tool prose cannot claim correction authority", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		store(db, "reading", "Measured 18");
		const evidence = { path: "measurements.txt", digest: Bun.SHA256.hash("18", "hex") };
		const first = node("reading", "18", { authority: "tool", evidence });
		ledger.observe(first);
		const stale = candidate(ledger, "reading");
		ledger.observe({ ...first, evidence: { ...evidence, digest: Bun.SHA256.hash("18\n", "hex") } });
		const hash = store(db, "proposal", "Try 20");
		const proposal = node("proposal", "20", { authority: "tool" });
		ledger.observeSemantic(proposal, hash, "correction", stale);
		expect(ledger.stats()).toMatchObject({ active: 1, disputed: 0 });
		ledger.observeSemantic(proposal, hash, "correction", candidate(ledger, "reading"));
		expect(decision(ledger, "proposal")).toMatchObject({ correction: false, status: "disputed" });
		expect(decision(ledger, "reading").status).toBe("disputed");
	});

	test("rejects changed, expired, forgotten or replaced sources after the asynchronous gap", () => {
		using db = openDatabase(":memory:");
		initBeam(db);
		const ledger = new BeliefLedger(db, "work");
		store(db, "first", "First statement");
		const first = node("first", "18");
		ledger.observe(first);
		const initial = candidate(ledger, "first");
		const editedHash = store(db, "edited", "Replace it with 20");
		expect(ledger.isCurrentSource("edited", editedHash)).toBe(true);
		db.run("UPDATE working_memory SET content = 'No longer relevant' WHERE id = 'edited'");
		expect(ledger.isCurrentSource("edited", editedHash)).toBe(false);
		ledger.observeSemantic(node("edited", "20"), editedHash, "correction", initial);
		const forgottenHash = store(db, "forgotten", "Replace it with 22");
		ledger.forget("forgotten");
		ledger.observeSemantic(node("forgotten", "22"), forgottenHash, "correction", initial);
		const next = node("pending", "24");
		const nextHash = store(db, next.sourceId, "Replace it with 24");
		db.run("UPDATE working_memory SET content = 'Rewritten, still 18' WHERE id = 'first'");
		ledger.observe(first);
		ledger.observeSemantic(next, nextHash, "correction", initial);
		expect(ledger.stats()).toMatchObject({ active: 1, superseded: 0 });
		const revised = candidate(ledger, "first");
		store(db, "winner", "Use 26");
		ledger.observe(node("winner", "26", { correction: true }));
		ledger.observeSemantic(next, nextHash, "correction", revised);
		const winner = candidate(ledger, "winner");
		db.run("UPDATE working_memory SET valid_until = '1990-01-01' WHERE id = 'winner'");
		ledger.observeSemantic(next, nextHash, "confirmation", winner);
		expect(ledger.stats()).toMatchObject({ active: 0, superseded: 1, confirmations: 0 });
		expect(ledger.decisions(["pending", "edited", "forgotten"], "a", "/soup").size).toBe(0);
	});
});
