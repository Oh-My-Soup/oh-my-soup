//! Protocol v2 `rpc_chunk` reassembly (mirrors the Python `_RpcFrameDecoder`).

use serde_json::Value;

/// Physical stdout frame limit a v2 server must advertise.
pub(crate) const MAX_FRAME_BYTES: i64 = 1024 * 1024;
/// Reassembled logical frame limit a v2 server must advertise.
pub(crate) const MAX_REASSEMBLED_BYTES: i64 = 64 * 1024 * 1024;
/// Largest decoded payload of one chunk.
const CHUNK_PAYLOAD_BYTES: usize = 256 * 1024;
/// Chunks needed for the largest logical frame: ceil(64 MiB / 256 KiB).
const MAX_CHUNK_COUNT: i64 =
	(MAX_REASSEMBLED_BYTES + CHUNK_PAYLOAD_BYTES as i64 - 1) / CHUNK_PAYLOAD_BYTES as i64;
const MAX_CHUNK_ID_CHARS: usize = 128;

struct PendingChunks {
	chunk_id:    String,
	count:       i64,
	byte_length: i64,
	next_index:  i64,
	bytes:       Vec<u8>,
}

/// Reassembles chunk sequences; every error is fatal to the transport.
#[derive(Default)]
pub(crate) struct FrameDecoder {
	pending: Option<PendingChunks>,
}

impl FrameDecoder {
	/// Feeds one physical frame; returns the logical frame once complete.
	pub(crate) fn push(&mut self, value: Value) -> Result<Option<Value>, String> {
		if value.get("type").and_then(Value::as_str) != Some("rpc_chunk") {
			if self.pending.is_some() {
				return Err("RPC chunk sequence was interrupted".to_owned());
			}
			if !value.is_object() {
				return Err("RPC frame must be a JSON object".to_owned());
			}
			return Ok(Some(value));
		}
		let chunk_id = value
			.get("chunkId")
			.and_then(Value::as_str)
			.unwrap_or_default();
		// `as_i64` rejects booleans, floats, and out-of-range integers.
		let index = value.get("index").and_then(Value::as_i64);
		let count = value.get("count").and_then(Value::as_i64);
		let byte_length = value.get("byteLength").and_then(Value::as_i64);
		let data = value
			.get("data")
			.and_then(Value::as_str)
			.unwrap_or_default();
		let (Some(index), Some(count), Some(byte_length)) = (index, count, byte_length) else {
			return Err("Invalid RPC chunk metadata".to_owned());
		};
		if chunk_id.is_empty()
			|| chunk_id.chars().count() > MAX_CHUNK_ID_CHARS
			|| index < 0
			|| !(2..=MAX_CHUNK_COUNT).contains(&count)
			|| index >= count
			|| !(MAX_FRAME_BYTES..=MAX_REASSEMBLED_BYTES).contains(&byte_length)
			|| data.is_empty()
		{
			return Err("Invalid RPC chunk metadata".to_owned());
		}
		// Move the first buffer into pending only after the chunk passes
		// validation.
		let mut first = Vec::new();
		let (bytes, sequence_error) = match &mut self.pending {
			Some(pending) => {
				let mismatch = pending.chunk_id != chunk_id
					|| pending.count != count
					|| pending.byte_length != byte_length
					|| pending.next_index != index;
				(&mut pending.bytes, mismatch.then_some("RPC chunk sequence mismatch"))
			},
			None => (&mut first, (index != 0).then_some("RPC chunk sequence must start at index 0")),
		};
		// Data and payload errors take precedence even for an out-of-order chunk.
		let limit = if sequence_error.is_some() {
			0
		} else {
			byte_length as usize
		};
		let remaining = limit.saturating_sub(bytes.len());
		let decoded =
			append_base64(data, bytes, limit).ok_or_else(|| "Invalid RPC chunk data".to_owned())?;
		if decoded > CHUNK_PAYLOAD_BYTES {
			return Err("RPC chunk payload exceeds the transport limit".to_owned());
		}
		if let Some(error) = sequence_error {
			return Err(error.to_owned());
		}
		if decoded > remaining {
			return Err("RPC chunk sequence exceeds its declared length".to_owned());
		}
		let pending = self.pending.get_or_insert_with(|| PendingChunks {
			chunk_id: chunk_id.to_owned(),
			count,
			byte_length,
			next_index: 0,
			bytes: first,
		});
		pending.next_index += 1;
		if pending.next_index < pending.count {
			return Ok(None);
		}
		if pending.bytes.len() as i64 != pending.byte_length {
			return Err("RPC chunk sequence length mismatch".to_owned());
		}
		let Some(pending) = self.pending.take() else {
			unreachable!("pending sequence checked above")
		};
		let text = String::from_utf8(pending.bytes)
			.map_err(|_| "Failed to decode reassembled RPC frame".to_owned())?;
		let frame: Value = serde_json::from_str(&text)
			.map_err(|_| "Failed to decode reassembled RPC frame".to_owned())?;
		if !frame.is_object() {
			return Err("RPC frame must be a JSON object".to_owned());
		}
		Ok(Some(frame))
	}
}

fn sextet(byte: u8) -> Option<u32> {
	let value = match byte {
		b'A'..=b'Z' => byte - b'A',
		b'a'..=b'z' => byte - b'a' + 26,
		b'0'..=b'9' => byte - b'0' + 52,
		b'+' => 62,
		b'/' => 63,
		_ => return None,
	};
	Some(u32::from(value))
}

/// Strict canonical standard base64 (padded, no whitespace, zero pad bits), so
/// only the encoding Python's `base64.b64encode` would produce is accepted;
/// `None` when malformed. Return the decoded length without appending if either
/// the chunk or the accumulated frame would exceed its limit.
fn append_base64(text: &str, out: &mut Vec<u8>, limit: usize) -> Option<usize> {
	let (quads, rest) = text.as_bytes().as_chunks::<4>();
	if !rest.is_empty() {
		return None;
	}
	let (last, body) = quads.split_last()?;
	let padding = last.iter().rev().take_while(|&&byte| byte == b'=').count();
	if padding > 2 {
		return None;
	}
	let mut tail = 0u32;
	for &byte in &last[..4 - padding] {
		tail = tail << 6 | sextet(byte)?;
	}
	tail <<= 6 * padding;
	if tail & ((1 << (8 * padding)) - 1) != 0 {
		return None;
	}
	let decoded = quads.len() * 3 - padding;
	let start = out.len();
	if decoded > CHUNK_PAYLOAD_BYTES || decoded > limit.saturating_sub(start) {
		return body
			.iter()
			.flatten()
			.all(|&byte| sextet(byte).is_some())
			.then_some(decoded);
	}
	if start + decoded > out.capacity() {
		let capacity = (out.capacity() * 2).max(start + decoded).min(limit);
		out.reserve_exact(capacity - start);
	}
	for &[a, b, c, d] in body {
		let (Some(a), Some(b), Some(c), Some(d)) = (sextet(a), sextet(b), sextet(c), sextet(d))
		else {
			out.truncate(start);
			return None;
		};
		let bits = a << 18 | b << 12 | c << 6 | d;
		out.extend_from_slice(&bits.to_be_bytes()[1..]);
	}
	out.extend_from_slice(&tail.to_be_bytes()[1..4 - padding]);
	Some(decoded)
}

#[cfg(test)]
fn encode_base64(bytes: &[u8]) -> String {
	const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
	for group in bytes.chunks(3) {
		let bits = group
			.iter()
			.enumerate()
			.fold(0u32, |bits, (index, &byte)| bits | u32::from(byte) << (16 - 8 * index));
		for index in 0..4 {
			if index <= group.len() {
				out.push(ALPHABET[(bits >> (18 - 6 * index) & 0x3f) as usize] as char);
			} else {
				out.push('=');
			}
		}
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn base64_is_strict_and_canonical() {
		for sample in
			[&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar", &[0xff, 0x00, 0x7f]]
		{
			let encoded = encode_base64(sample);
			if !sample.is_empty() {
				let mut decoded = Vec::new();
				assert_eq!(append_base64(&encoded, &mut decoded, sample.len()), Some(sample.len()));
				assert_eq!(decoded, sample);
			}
		}
		assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
		assert_eq!(encode_base64(b"fo"), "Zm8=");
		// The last two have non-zero pad bits, which lenient decoders accept.
		for invalid in ["Zm8", "Zm=8", "Zm8=Zm8=", "Zm 8", "Zm9=", "Zh=="] {
			assert!(append_base64(invalid, &mut Vec::new(), 3).is_none());
		}
	}

	#[test]
	fn failed_chunks_leave_the_accumulator_unchanged() {
		let mut bytes = b"foo".to_vec();
		assert_eq!(append_base64("YmFy", &mut bytes, 5), Some(3));
		assert_eq!(bytes, b"foo");
		assert_eq!(append_base64("YmFy!!!!YmFy", &mut bytes, 12), None);
		assert_eq!(bytes, b"foo");
		assert_eq!(append_base64("YmFy", &mut bytes, 6), Some(3));
		assert_eq!(bytes, b"foobar");
	}
}
