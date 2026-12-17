/** @jsxImportSource @oh-my-soup/pi-tui */
/**
 * Notes: saved reference notes (session, project or issue scope). The call
 * reads `Notes set key`; the result names the note count and storage (and a
 * non-session scope and issue) and lists one `key: text` row per note
 * (with its last-set time when `notes.timestamps` is on), `(no notes)` when
 * there are none, or the error.
 *
 * Terminal look: `notes` (`src/ui/styles/tools/notes.ts`).
 */
import { sanitizeText } from "@oh-my-soup/pi-utils";
import type { TspSpan } from "@oh-my-soup/pi-wire";
import { formatNoteTimestamp } from "../../session/important-notes";
import { singleLine } from "../../utils/text-width";
import type { ToolPresenter, ToolView } from "./contract";
import { resultText } from "./default";
import { registerToolPresenter } from "./registry";

export interface NotesArgs {
	readonly op?: unknown;
	readonly scope?: unknown;
	readonly issue?: unknown;
	readonly key?: unknown;
}

export interface NotesDetails {
	readonly notes?: readonly { readonly key: string; readonly text: string; readonly updatedAt?: string }[];
	readonly storage?: string;
	readonly scope?: string;
	readonly issue?: string;
	/** Session scope only: notes carry their last-set time. */
	readonly timestamps?: boolean;
}

/** Terminal facts of the `notes` look. */
export type NotesTerm = {
	readonly look: "notes";
	readonly result?: boolean;
	/** The call line after the title (`set scope key`). */
	readonly description?: string;
	/** Result facts after the title: count, storage, scope, issue. */
	readonly meta?: readonly string[];
	/** One `key: text` line per note. */
	readonly lines?: readonly string[];
	readonly error?: string;
};

/** Rows shown while collapsed. */
const NOTES_PREVIEW = 8;

function label(...parts: (string | undefined)[]): TspSpan[] {
	const spans: TspSpan[] = [{ s: "toolTitle strong", t: "Notes" }];
	for (const part of parts) if (part) spans.push({ t: " " }, { s: "muted", t: part });
	return spans;
}

export const notesPresenter: ToolPresenter<NotesArgs, NotesDetails> = {
	inline: true,
	merge: true,
	call(args) {
		const text = (value: unknown): string => (typeof value === "string" ? value : "");
		const scope = args.issue !== undefined ? "issue" : text(args.scope) || "session";
		const issue = scope === "issue" ? text(args.issue) : "";
		const parts =
			scope === "session" ? [text(args.op), text(args.key)] : [text(args.op), scope, issue, text(args.key)];
		const description = singleLine(sanitizeText(parts.filter(Boolean).join(" ")));
		return {
			label: label(description),
			term: { look: "notes", description } satisfies NotesTerm,
		};
	},
	result(result): ToolView {
		const details = result.details;
		const notes = details?.notes ?? [];
		const scope = details?.scope ?? "session";
		const meta = [String(notes.length), details?.storage ?? "memory"];
		if (scope !== "session") meta.push(scope);
		if (scope !== "session" && details?.issue) meta.push(singleLine(sanitizeText(details.issue)));
		if (result.isError) {
			const message = sanitizeText(resultText(result).trim() || "Notes failed");
			return {
				label: label(meta.join(" · ")),
				tone: "error",
				body: <text role="oms.tool.error" spans={[{ s: "error", t: message }]} wrap="word" />,
				term: { look: "notes", result: true, meta, error: message } satisfies NotesTerm,
			};
		}
		const stamps = details?.timestamps === true;
		const rows = notes.map(note => ({
			key: singleLine(sanitizeText(note.key)),
			stamp: stamps && note.updatedAt ? formatNoteTimestamp(note.updatedAt) : undefined,
			text: singleLine(sanitizeText(note.text)),
		}));
		return {
			label: label(meta.join(" · ")),
			preview: { lines: NOTES_PREVIEW },
			body:
				rows.length > 0 ? (
					<list role="oms.tool.notes.list">
						{rows.map(row => (
							<item
								key={row.key}
								label={[{ s: "accent", t: row.key }]}
								value={row.stamp ? [{ s: "dim", t: row.stamp }] : undefined}
								detail={[{ s: "toolOutput", t: row.text }]}
							/>
						))}
					</list>
				) : (
					<text spans={[{ s: "dim", t: "(no notes)" }]} wrap="word" />
				),
			term: {
				look: "notes",
				result: true,
				meta,
				lines: rows.map(row => `${row.key}${row.stamp ? ` (${row.stamp})` : ""}: ${row.text}`),
			} satisfies NotesTerm,
		};
	},
};

registerToolPresenter("notes", notesPresenter);
