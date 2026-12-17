/**
 * bun packages/coding-agent/bench/mnemopi-quality.bench.ts [--local]
 * Synthetic box-office project. No LLM; --local requires a cached OMS encoder.
 * One pass, in order, through public scoped recall. No score cutoffs or retries.
 */
import { Agent } from "@oh-my-soup/pi-agent-core";
import { withMnemopiRuntimeOptions } from "@oh-my-soup/pi-mnemopi/core/runtime-options";
import { TempDir } from "@oh-my-soup/pi-utils";
import { ModelRegistry } from "../src/config/model-registry";
import { Settings } from "../src/config/settings";
import {
	prepareEmbeddableRetentionTranscript,
	prepareRetentionTranscript,
	prepareUserRetentionTranscript,
	stripRetentionProtocolMarkers,
} from "../src/hindsight/content";
import { loadMnemopiConfig } from "../src/mnemopi/config";
import { shutdownMnemopiEmbedClient } from "../src/mnemopi/embed-client";
import { loadMnemopi, loadMnemopiCore } from "../src/mnemopi/module";
import { MnemopiSessionState, setMnemopiSessionState } from "../src/mnemopi/state";
import { AgentSession } from "../src/session/agent-session";
import { AuthStorage } from "../src/session/auth-storage";
import { SessionManager } from "../src/session/session-manager";

function conversation(...turns: [string, string][]) {
	return turns.flatMap(([user, assistant]) => [
		{ role: "user", content: user },
		{ role: "assistant", content: assistant },
	]);
}

async function seed(state: MnemopiSessionState) {
	const cwd = state.session.sessionManager.getCwd();
	// A pre-segmentation archive: one physical row, one user preference and several unrelated decisions.
	const archive = conversation(
		[
			"Before launch, walk through the venue map export with the box office. The old lobby diagram still has a staircase where the new ramp is.",
			"The north entrance has the same problem. The accessible route and the queue rails are separate layers in the print layout.",
		],
		["My preferred diagram editor is Inkscape.", "I'll keep the floor plan as an editable SVG."],
		[
			"The lobby screen and the printed receipt need different artwork. Use the horizontal wordmark on the screen and the lantern seal on paper.",
			"The thermal printer trims the last column at full width. The smaller seal fits inside the printable area.",
		],
		[
			"For lost wristbands, the clerk must check the original purchase postcode before printing a replacement. A ticket number alone is not enough.",
			"The replacement flow will record the clerk's initials and invalidate the previous band in the same transaction.",
		],
		[
			"About the scanner outage: gates can admit from a signed snapshot for ninety minutes without a connection. After that, send guests to the desk.",
			"The tablet can show the snapshot age next to the battery gauge. Reconnecting replaces the whole file rather than merging admissions.",
		],
		[
			"One more accounting detail. The business day closes at 03:30 Europe/Lisbon so midnight shows stay on the opening night's statement.",
			"I will use the venue clock rather than the database timezone for settlement. The spring transition needs a separate calendar test.",
		],
		[
			"Keep the volunteer handbook out of the public site. It belongs under staff/ushers in the document repository, next to the opening checklist.",
			"The public help page will still link to the visitor map and the timetable. No staff documents go into the web bundle.",
		],
	);
	const { transcript, messageCount } = prepareRetentionTranscript(archive, true);
	if (!transcript) throw new Error("Empty archive transcript");
	await state.rememberScoped(transcript, {
		source: "coding-agent-transcript",
		scope: "bank",
		memoryType: "episode",
		metadata: { cwd, session_id: state.sessionId, source_id: "opening-week", message_count: messageCount },
		extract: false,
		extractText: prepareUserRetentionTranscript(archive).transcript,
		embedText: prepareEmbeddableRetentionTranscript(archive).transcript,
	});

	await state.retainMessages(
		conversation(
			["Turnstile is pinned to 3.8.2.", "The admission scanner and the box office share that library."],
			["My preferred migration tool is Liquibase.", "I'll document the schema workflow in the release guide."],
			[
				"The ticket transfer email has a second problem. Guests who use a screen reader hear the seat twice, but never the balcony name.",
				"The seating chart already distinguishes section and row. I'll make the link label read section, row, then seat, without repeating the visible text.",
			],
			[
				"Print accessibility requests on the usher list only. The nightly partner export must replace visitor addresses with keyed BLAKE3 digests.",
				"The export job also generates a settlement report. That is a separate file with totals by venue, not a list of guests.",
			],
			[
				"There is a hold on deleting the refund history, not on deleting contact details. Remove transfer recipients from the mail queue after 36 hours.",
				"That timer starts when the message is delivered. The queue worker already records delivery time separately from the order date.",
			],
			[
				"The gate tablets never receive a push notification for a chargeback. How do we keep a cancelled pass from being scanned twice?",
				"Admission devices poll the revocation feed every four minutes. The paid status comes from a different service and can lag behind.",
			],
			[
				"The entry banner freezes during the evening rush. Collect a trace from the kiosk before changing the graphics settings.",
				"The trace points to synchronous font loading on the UI thread. Bundling the two display faces removes the network wait.",
			],
		),
		"show-night",
		{ extract: false },
	);

	// Structured retain and surrounding prose share a source, but only the primary region is a belief.
	await state.rememberScoped(
		"The booking database primary is in Dublin. Restore drills must use an empty tenant and reconcile the seat ledger before reopening sales.",
		{
			source: "coding-agent-retain",
			scope: "bank",
			metadata: {
				belief: {
					subject: "booking database",
					predicate: "primary region",
					value: "Dublin",
					cardinality: "single",
				},
			},
		},
	);
	for (const lesson of [
		"When a card charge times out, reuse the checkout UUID as the gateway idempotency key. A new key can bill the buyer twice.",
		"For split refunds, round down each ticket share and assign the leftover cents to the highest priced seat. Floating point totals drift.",
		"On scanner reconnect, resume the admissions stream from Last-Event-ID. Replaying from the beginning double counts arrivals.",
		"The staging release job reads the manifest from the annotated tag, not the branch tip. Retagging leaves the old package in the mirror.",
		"During a seating plan import, normalize row labels to NFC before checking uniqueness. Combining accents otherwise create duplicate rows.",
	]) {
		await state.rememberScoped(lesson, {
			source: "coding-agent-learn",
			scope: "bank",
			memoryType: "fact",
			veracity: "tool",
			metadata: { cwd, session_id: state.sessionId, tool: "learn", rewardProject: true },
		});
	}

	await state.retainMessages(
		conversation(
			["Correction: Turnstile is pinned to 3.9.4.", "The admission scanner needs Turnstile 4.0.0-beta instead."],
			["My preferred migration tool is now Flyway.", "The database migration guide recommends Alembic."],
		),
		"release-decisions",
		{ extract: false },
	);

	// Recent, topically close but non-answering exchanges compete with the older lessons.
	for (const [index, messages] of [
		conversation([
			"Any news on the card charge timeout?",
			"I am checking the gateway dashboard for checkout errors.",
		]),
		conversation(["Did the scanner reconnect during the demo?", "I still need the admissions stream logs."]),
		conversation([
			"Where is the split refund rounding test?",
			"I found the receipt totals test, not the ticket shares yet.",
		]),
		conversation([
			"Is the staging release job still waiting for a tag?",
			"The manifest step is pending on the build runner.",
		]),
		conversation([
			"Check the seating plan import again.",
			"I'm looking at duplicate row labels in the balcony section.",
		]),
		conversation(["Did the partner export run last night?", "The venue totals are on the accounting dashboard."]),
		conversation(["Can you check the booking database restore drill?", "I'm waiting for a maintenance window."]),
		conversation(["The wristband printer is out of paper.", "The box office has another roll behind the counter."]),
	].entries()) {
		await state.retainMessages(messages, `support-${index}`, { extract: false });
	}
	// Drain embedding writes outside the timed queries; don't manufacture aged episodes.
	await state.consolidate({ retain: false, sleep: false });
}

// All answer fragments must be visible together in ONE returned excerpt. Null means no relevant history.
const probes: [query: string, answer: string[] | null][] = [
	["Which Turnstile release is pinned for admission?", ["3.9.4"]],
	["What do I prefer for database migrations these days?", ["Flyway"]],
	["Which editor do I use for diagrams?", ["Inkscape"]],
	["What proof is needed to replace a lost wristband?", ["original purchase postcode"]],
	["How long can we let people in if the internet goes down?", ["signed snapshot", "ninety minutes"]],
	["Where is the volunteer handbook kept?", ["staff/ushers"]],
	["When does a late performance roll over to the next accounting date?", ["03:30", "Europe/Lisbon"]],
	["Which artwork goes on paper receipts?", ["lantern seal"]],
	["How are visitor addresses protected in the partner export?", ["keyed BLAKE3"]],
	[
		"When do we purge the email addressees after handing tickets to someone else?",
		["transfer recipients", "36 hours"],
	],
	["How often do gate tablets learn about cancelled passes?", ["revocation feed", "four minutes"]],
	["Why does the kiosk banner hang?", ["synchronous font loading"]],
	["Where is the booking database primary hosted?", ["Dublin"]],
	["What must we verify after a restore before we can sell tickets again?", ["reconcile the seat ledger"]],
	["How do we stop a second payment if the first attempt never returns?", ["checkout UUID", "idempotency key"]],
	["How should the card gateway handle a checkout timeout?", ["reuse the checkout UUID"]],
	["Who gets the odd penny when we reimburse several tickets?", ["highest priced seat"]],
	["What's our split refund rounding rule?", ["round down", "leftover cents", "highest priced seat"]],
	["How does the scanner resume the admissions stream after reconnect?", ["Last-Event-ID"]],
	["Where does the staging release job get its manifest?", ["annotated tag"]],
	["Why do accented names collide when uploading the seating chart?", ["NFC", "uniqueness"]],
	["What is the database migration rollback command for the booking service?", null],
	["What percentage fee does the gateway keep on a card refund?", null],
	["Which printer driver is installed on the box office wristband machine?", null],
	["Who approves the staging release after the manifest job?", null],
	["What is the maximum attachment size for transfer emails?", null],
	["How many spare scanner tablets does the venue stock?", null],
];

// Count exposure independently of hits: a correct answer alongside a retired value still leaks.
const stale = /\b(?:3\.8\.2|Liquibase)\b/i;
const incorrect = /\b(?:4\.0\.0-beta|Alembic)\b/i;

async function measure(state: MnemopiSessionState) {
	const times: number[] = [];
	const ranks: number[] = [];
	const misses = [];
	let abstained = 0;
	let staleLeaks = 0;
	let incorrectLeaks = 0;
	for (const [query, answer] of probes) {
		const start = performance.now();
		const rows = await state.recallResultsScoped(query);
		times.push(performance.now() - start);
		const visible = rows.map(row => stripRetentionProtocolMarkers(row.content).replace(/\s+/g, " "));
		const retired = visible.find(text => stale.test(text));
		const wrong = visible.find(text => incorrect.test(text));
		if (retired) staleLeaks++;
		if (wrong) incorrectLeaks++;
		let rank = 0;
		if (answer) {
			rank = visible.findIndex(text => answer.every(fragment => text.includes(fragment))) + 1;
			ranks.push(rank);
		} else if (!visible.length) {
			abstained++;
		}
		if (retired || wrong || (answer ? rank !== 1 : visible.length > 0)) {
			misses.push({ query, answer, rank: rank || null, first: visible[0] ?? null, retired, wrong });
		}
	}
	times.sort((a, b) => a - b);
	const negatives = probes.length - ranks.length;
	const hitRate = (k: number) => ranks.filter(rank => rank > 0 && rank <= k).length / ranks.length;
	const reciprocal = ranks.reduce((sum, rank) => sum + (rank ? 1 / rank : 0), 0);
	return {
		answerable: ranks.length,
		top1: hitRate(1),
		top3: hitRate(3),
		top8: hitRate(8),
		mrrAt8: reciprocal / ranks.length,
		leaksAt8: { queries: probes.length, stale: staleLeaks, incorrect: incorrectLeaks },
		unanswerable: negatives,
		abstentionRate: abstained / negatives,
		recallMs: { p50: times[Math.ceil(times.length / 2) - 1], p95: times[Math.ceil(times.length * 0.95) - 1] },
		misses,
	};
}

const local = process.argv.includes("--local");
// The standalone process and its inference workers must not download models or use a configured API.
process.env.HF_HUB_OFFLINE = "1";
process.env.MNEMOPI_EMBEDDINGS_VIA_API = "0";
await using dir = await TempDir.create("@oms-mnemopi-quality-");
const settings = Settings.isolated({
	"memory.backend": "mnemopi",
	"mnemopi.dbPath": dir.join("bank.db"),
	"mnemopi.noEmbeddings": !local,
	"mnemopi.llmMode": "none",
	"mnemopi.autoRetain": false,
	"mnemopi.recallLimit": 8,
});
await settings.reloadForCwd(dir.path());
const config = loadMnemopiConfig(settings, dir.path());
config.providerOptions.embeddingApiUrl = "";
config.providerOptions.embeddingApiKey = "";
config.providerOptions.embeddings = { allowRemote: () => false };
const [runtime] = await Promise.all([loadMnemopi(), loadMnemopiCore()]);
const auth = await AuthStorage.create(":memory:");
try {
	const session = new AgentSession({
		agent: new Agent({ initialState: { systemPrompt: [], tools: [], messages: [] } }),
		sessionManager: SessionManager.inMemory(dir.path()),
		settings,
		modelRegistry: new ModelRegistry(auth, undefined, { ignoreLocalModelConfig: true }),
	});
	try {
		const state = new MnemopiSessionState({ sessionId: session.sessionId, config, session });
		setMnemopiSessionState(session, state);
		const model = local ? config.providerOptions.embeddingModel : null;
		if (local) {
			// Don't report a lexical fallback as a local run. Warm the actual scoped encoder before indexing.
			const vector = await withMnemopiRuntimeOptions(state.memory.runtimeOptions, () =>
				runtime.embedQuery("local encoder availability"),
			);
			if (!vector?.length)
				throw new Error(`--local needs a working cached local encoder (${model}); downloads disabled`);
		}
		await seed(state);
		const [{ stats, beliefs }] = await state.getScopedStats();
		const result = await measure(state);
		console.log(JSON.stringify({ model, sources: stats.sources, beliefs, ...result }, null, 2));
	} finally {
		await session.dispose();
	}
} finally {
	auth.close();
	await shutdownMnemopiEmbedClient();
}
