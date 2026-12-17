/**
 * Collab link and wire-envelope helpers for browser guests. The link codec is
 * implemented in `@oh-my-soup/pi-wire` and shared with the coding-agent host;
 * the envelope helpers mirror the host's `collab/protocol.ts`.
 *
 * Link format: `ws(s)://<host[:port]>/<optional-prefix>/r/<roomId>.<base64url-32-byte-key>`
 * Wire envelope: `[4B uint32 BE peerId][sealed payload]` — the guest always
 * sends peerId 0; the relay rewrites it to the sender's id.
 */
import { ENVELOPE_HEADER_LENGTH } from "@oh-my-soup/pi-wire";

export type { ParsedCollabLink } from "@oh-my-soup/pi-wire";
export {
	COLLAB_PROTO,
	DEFAULT_RELAY_URL,
	decodeBase64Url,
	ENVELOPE_HEADER_LENGTH,
	encodeBase64Url,
	formatCollabLink,
	generateRoomId,
	parseCollabLink,
	ROOM_ID_BYTES,
} from "@oh-my-soup/pi-wire";

export function packEnvelope(peerId: number, sealed: Uint8Array): Uint8Array<ArrayBuffer> {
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
