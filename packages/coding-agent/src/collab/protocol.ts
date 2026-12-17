/**
 * Collab live-session wire protocol.
 *
 * Hub topology: the host is authoritative, guests never peer. All session
 * payloads (`CollabFrame`) travel AES-256-GCM sealed; the relay only sees the
 * plaintext envelope (`[4B uint32 BE peerId][sealed payload]`) plus TEXT JSON
 * control messages that carry no session data.
 */

import type { AssistantMessage, ImageContent } from "@oh-my-soup/pi-ai";
import type {
	BusChannel,
	CollabUiRequest,
	GuestFrame,
	HistoryPage,
	HostFrame,
	Participant,
	TranscriptFileIdentity,
	AgentSnapshot as WireAgentSnapshot,
} from "@oh-my-soup/pi-wire";
import {
	DEFAULT_RELAY_URL,
	ENVELOPE_HEADER_LENGTH,
	formatCollabLink,
	normalizeRelayBaseUrl,
	ROOM_ID_BYTES,
} from "@oh-my-soup/pi-wire";
import type { CollabStreamPatch } from "@oh-my-soup/pi-wire/collab-stream";
import type { CollabSessionState } from "../modes/view-model/status-line/types";
import type { AgentSessionEvent } from "../session/agent-session";
import type { SessionEntry, SessionHeader } from "../session/session-entries";

export type {
	CollabPromptDetails,
	CollabUiRequest,
	CollabUiRequestDraft,
	CollabUiResponseValue,
	CollabUiSelectItem,
	ParsedCollabLink,
	RelayControlMessage,
	RelayControlToGuest,
	RelayControlToHost,
} from "@oh-my-soup/pi-wire";
export {
	COLLAB_PROMPT_MESSAGE_TYPE,
	COLLAB_PROTO,
	formatCollabLink,
	generateRoomId,
	parseCollabLink,
} from "@oh-my-soup/pi-wire";
export { DEFAULT_RELAY_URL, ENVELOPE_HEADER_LENGTH, ROOM_ID_BYTES };

export type CollabParticipant = Participant;
export type AgentSnapshot = WireAgentSnapshot;

export type { CollabSessionState };

/**
 * Encrypted payload frames (inside AES-GCM, JSON). The wire package pins the
 * JSON skeleton (`WireFrame`); host-side frames carry the rich session types
 * that serialize into those shapes.
 */
export type CollabFrame =
	// guest -> host (every guest frame but prompt is taken verbatim from the wire grammar)
	| Exclude<GuestFrame, { t: "prompt" }>
	| { t: "prompt"; text: string; images?: ImageContent[]; followUp?: true }
	// host -> guest
	| {
			t: "welcome";
			proto: number;
			header: SessionHeader;
			state: CollabSessionState;
			agents: AgentSnapshot[];
			/**
			 * Total number of `SessionEntry` items the host will deliver in the
			 * `snapshot-chunk` frames that follow. The guest stays in the
			 * snapshot-loading phase until it has accumulated that many entries
			 * (or a chunk arrives with `final: true`).
			 */
			entryCount: number;
			/** True when this peer joined through a read-only (view) link. */
			readOnly?: boolean;
			history?: HistoryPage;
	  }
	/**
	 * Targeted snapshot fragment delivered after `welcome`. Splits a large
	 * transcript across many small frames, paced by the guest's `snapshot-ack`s
	 * so a relay's per-guest queue never overflows while a slow guest syncs; the
	 * guest's per-chunk progress timeout resets with each one. Other frames keep
	 * flowing meanwhile, and the guest holds them until the snapshot is in place.
	 * The last chunk carries `final: true` so the guest can finalize the replica.
	 */
	| { t: "snapshot-chunk"; entries: SessionEntry[]; final: boolean }
	| { t: "entry"; entry: SessionEntry }
	| { t: "event"; event: AgentSessionEvent }
	| { t: "stream"; id: number; revision: number; message: AssistantMessage }
	| { t: "stream-delta"; id: number; previousRevision: number; revision: number; patch: CollabStreamPatch }
	| { t: "history"; reqId: number; entries: SessionEntry[]; page: HistoryPage; error?: string }
	| { t: "state"; state: CollabSessionState }
	/** Mirrored EventBus traffic (task subagent lifecycle/progress channels only). */
	| { t: "bus"; channel: BusChannel; data: unknown }
	/** Full agent-registry snapshot (debounced on registry change). */
	| { t: "agents"; agents: AgentSnapshot[] }
	| { t: "ui-request"; request: CollabUiRequest }
	| { t: "ui-request-end"; reqId: number }
	/**
	 * Targeted reply to fetch-transcript: whole JSONL lines from the first line
	 * start at or after `fromByte`, bounded like a `transcript-page`; `newSize` is
	 * the next offset. `error` marks a terminal read failure that guests must
	 * surface without hot retrying. `file`: the identity of the file read, absent
	 * on an error or a start-over (`text: ""`, `newSize: 0` for a
	 * `file`/`atRecordStart` mismatch).
	 */
	| { t: "transcript"; reqId: number; text: string; newSize: number; error?: string; file?: TranscriptFileIdentity }
	/** Paged transcript reads and guest-run commands carry no rich session types: taken verbatim from the wire grammar. */
	| Extract<HostFrame, { t: "transcript-page" | "commands" | "command-output" | "command-end" | "completions" }>
	| { t: "bye"; reason: string }
	| { t: "error"; message: string };

// ═══════════════════════════════════════════════════════════════════════════
// Pre-serialized frames: the host bounds replicated payloads by serializing
// them, so the frames that carry them are assembled from that JSON instead of
// stringifying the payload a second time.
// ═══════════════════════════════════════════════════════════════════════════

declare const encodedFrameBrand: unique symbol;

/** A `CollabFrame`'s JSON form, produced only by the encoders below. */
export type EncodedFrame = string & { readonly [encodedFrameBrand]: true };

/**
 * Field table for a `CollabFrame` variant: its tag under `t`, every other
 * field mapped to its own name. Annotating an encoder's table with this makes
 * renaming, adding, or removing a field of that variant a type error here.
 */
type FrameFields<T extends CollabFrame["t"]> = {
	readonly [K in keyof Extract<CollabFrame, { t: T }>]-?: K extends "t" ? T : K;
};

const ENTRY_FIELDS: FrameFields<"entry"> = { t: "entry", entry: "entry" };
const EVENT_FIELDS: FrameFields<"event"> = { t: "event", event: "event" };
const SNAPSHOT_CHUNK_FIELDS: FrameFields<"snapshot-chunk"> = {
	t: "snapshot-chunk",
	entries: "entries",
	final: "final",
};
const HISTORY_FIELDS: FrameFields<"history"> = {
	t: "history",
	reqId: "reqId",
	entries: "entries",
	page: "page",
	error: "error",
};
const STREAM_FIELDS: FrameFields<"stream"> = {
	t: "stream",
	id: "id",
	revision: "revision",
	message: "message",
};
const STREAM_DELTA_FIELDS: FrameFields<"stream-delta"> = {
	t: "stream-delta",
	id: "id",
	previousRevision: "previousRevision",
	revision: "revision",
	patch: "patch",
};

const ENTRY_FRAME_HEAD = `{"t":"${ENTRY_FIELDS.t}","${ENTRY_FIELDS.entry}":`;
const EVENT_FRAME_HEAD = `{"t":"${EVENT_FIELDS.t}","${EVENT_FIELDS.event}":`;
const SNAPSHOT_CHUNK_HEAD = `{"t":"${SNAPSHOT_CHUNK_FIELDS.t}","${SNAPSHOT_CHUNK_FIELDS.entries}":[`;
const SNAPSHOT_CHUNK_FINAL = `],"${SNAPSHOT_CHUNK_FIELDS.final}":`;

/** The single construction point of {@link EncodedFrame}. */
function encodedFrame(json: string): EncodedFrame {
	return json as EncodedFrame;
}

/** `{ t: "entry", entry }` from the entry's JSON. */
export function encodeEntryFrame(entryJson: string): EncodedFrame {
	return encodedFrame(`${ENTRY_FRAME_HEAD}${entryJson}}`);
}

/** `{ t: "event", event }` from the event's JSON. */
export function encodeEventFrame(eventJson: string): EncodedFrame {
	return encodedFrame(`${EVENT_FRAME_HEAD}${eventJson}}`);
}

/** `{ t: "snapshot-chunk", entries, final }` from each entry's JSON. */
export function encodeSnapshotChunk(entryJsons: readonly string[], final: boolean): EncodedFrame {
	return encodedFrame(`${SNAPSHOT_CHUNK_HEAD}${entryJsons.join(",")}${SNAPSHOT_CHUNK_FINAL}${final}}`);
}

/** Bounded history entries are already serialized by the host's page selector. */
export function encodeHistoryFrame(
	reqId: number,
	entries: readonly string[],
	page: HistoryPage,
	error?: string,
): EncodedFrame {
	const f = HISTORY_FIELDS;
	return encodedFrame(
		`{"t":"${f.t}","${f.reqId}":${reqId},"${f.entries}":[${entries.join(",")}],"${f.page}":${JSON.stringify(page)}${error === undefined ? "" : `,"${f.error}":${JSON.stringify(error)}`}}`,
	);
}

export function encodeStreamFrame(id: number, revision: number, messageJson: string): EncodedFrame {
	const f = STREAM_FIELDS;
	return encodedFrame(`{"t":"${f.t}","${f.id}":${id},"${f.revision}":${revision},"${f.message}":${messageJson}}`);
}

export function encodeStreamDeltaFrame(
	id: number,
	previousRevision: number,
	revision: number,
	patchJson: string,
): EncodedFrame {
	const f = STREAM_DELTA_FIELDS;
	return encodedFrame(
		`{"t":"${f.t}","${f.id}":${id},"${f.previousRevision}":${previousRevision},"${f.revision}":${revision},"${f.patch}":${patchJson}}`,
	);
}

// ═══════════════════════════════════════════════════════════════════════════
// Wire envelope: [4B uint32 BE peerId][sealed payload]
// Host→relay: peerId 0 broadcasts to all guests; peerId N targets guest N.
// Guest→relay: always 0; the relay rewrites it to the sender's id.
// ═══════════════════════════════════════════════════════════════════════════

export function packEnvelope(peerId: number, sealed: Uint8Array): Uint8Array {
	const out = new Uint8Array(ENVELOPE_HEADER_LENGTH + sealed.byteLength);
	new DataView(out.buffer).setUint32(0, peerId, false);
	out.set(sealed, ENVELOPE_HEADER_LENGTH);
	return out;
}

export function unpackEnvelope(data: Uint8Array): { peerId: number; payload: Uint8Array } | null {
	if (data.byteLength < ENVELOPE_HEADER_LENGTH) return null;
	const peerId = new DataView(data.buffer, data.byteOffset, ENVELOPE_HEADER_LENGTH).getUint32(0, false);
	return { peerId, payload: data.subarray(ENVELOPE_HEADER_LENGTH) };
}

/** Rewrite the peerId in place without copying the payload. */
export function rewriteEnvelopePeer(data: Uint8Array, peerId: number): void {
	new DataView(data.buffer, data.byteOffset, ENVELOPE_HEADER_LENGTH).setUint32(0, peerId, false);
}

// ═══════════════════════════════════════════════════════════════════════════
// Links: the relay link itself (`formatCollabLink`/`parseCollabLink`) lives in
// the wire package; the browser deep link wraps it in the web UI's fragment.
// ═══════════════════════════════════════════════════════════════════════════

function normalizeCollabWebBaseUrl(relayUrl: string, webUrl?: string): string | null {
	const explicitWebUrl = webUrl?.trim();
	if (!explicitWebUrl) {
		const normalized = normalizeRelayBaseUrl(relayUrl);
		if ("error" in normalized) throw new Error(normalized.error);
		return normalized.baseUrl === DEFAULT_RELAY_URL ? `https://${normalized.baseUrl.slice("wss://".length)}` : null;
	}

	let url: URL;
	try {
		url = new URL(explicitWebUrl);
	} catch {
		throw new Error("collab.webUrl must start with http:// or https://");
	}
	if (url.protocol !== "http:" && url.protocol !== "https:") {
		throw new Error("collab.webUrl must start with http:// or https://");
	}
	if (url.search || url.hash) {
		throw new Error("collab.webUrl must not include a query string or fragment");
	}
	const path = url.pathname.replace(/\/+$/, "");
	return `${url.origin}${path}`;
}

/**
 * Render the browser deep link. The browser UI may be hosted separately from
 * the relay; the fragment always carries the relay-specific collab link, so
 * room secrets stay out of HTTP path and query bytes. Custom relays require
 * an explicit web UI URL; only the default relay has a known browser UI.
 */
export function formatCollabWebLink(
	relayUrl: string,
	roomId: string,
	key: Uint8Array,
	writeToken?: Uint8Array,
	webUrl?: string,
): string | null {
	const webBaseUrl = normalizeCollabWebBaseUrl(relayUrl, webUrl);
	if (webBaseUrl === null) return null;
	return `${webBaseUrl}/#${formatCollabLink(relayUrl, roomId, key, writeToken)}`;
}
