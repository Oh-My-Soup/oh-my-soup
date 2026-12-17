/**
 * AES-256-GCM sealing for collab frames (browser-safe mirror of
 * `@oh-my-soup/pi-coding-agent/src/collab/crypto.ts` — WebCrypto only).
 *
 * The room key lives only in the link fragment; the relay sees opaque bytes.
 * Sealed layout: `[12B IV][ciphertext+tag]`.
 */
import { openText, sealText } from "@oh-my-soup/pi-utils/aes-gcm";
import { asStrictBytes } from "@oh-my-soup/pi-utils/bytes";
import type { WireFrame } from "@oh-my-soup/pi-wire";

const AES_ALGORITHM = "AES-GCM";
const IV_LENGTH = 12;
const KEY_LENGTH = 32;

export type RoomKey = CryptoKey;

export function generateRoomKey(): Uint8Array {
	const key = new Uint8Array(KEY_LENGTH);
	crypto.getRandomValues(key);
	return key;
}

export function importRoomKey(raw: Uint8Array): Promise<RoomKey> {
	if (raw.byteLength !== KEY_LENGTH) {
		throw new Error(`Room key must be ${KEY_LENGTH} bytes, got ${raw.byteLength}`);
	}
	return crypto.subtle.importKey("raw", asStrictBytes(raw), AES_ALGORITHM, false, ["encrypt", "decrypt"]);
}

export async function seal(key: RoomKey, frame: WireFrame): Promise<Uint8Array> {
	return sealText(key, JSON.stringify(frame));
}

/** {@link seal} for a frame already serialized to UTF-8 JSON. */
export async function sealPlaintext(key: RoomKey, plaintext: Uint8Array<ArrayBuffer>): Promise<Uint8Array> {
	const iv = new Uint8Array(IV_LENGTH);
	crypto.getRandomValues(iv);
	const ciphertext = new Uint8Array(await crypto.subtle.encrypt({ name: AES_ALGORITHM, iv }, key, plaintext));
	const out = new Uint8Array(IV_LENGTH + ciphertext.byteLength);
	out.set(iv, 0);
	out.set(ciphertext, IV_LENGTH);
	return out;
}

/** Inverse of {@link seal}. Throws on auth failure or malformed input. */
export async function open(key: RoomKey, data: Uint8Array): Promise<WireFrame> {
	return JSON.parse(await openText(key, data)) as WireFrame;
}
