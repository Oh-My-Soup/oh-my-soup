//! One synchronous submission interns every file in a batch. The queue,
//! pipelines and buffers persist; automatic callers never wait for the queue.

use std::{cell::OnceCell, slice, sync::Mutex, thread};

use anyhow::Result;
use pi_vulkan::{Compute, spirv};

use crate::{BatchMode, Device, LinePair, MAX_BYTES, MAX_PAIRS, MAX_TOKENS, Matched, TextToken};

const SPV: &[u8] = include_bytes!("diff.spv");
static CODE: [u32; SPV.len() / 4] = spirv(SPV);

const DATA: usize = 0;
const WORK: usize = 1;
const TOTALS: usize = 2;
const IO: usize = 3;
const DATA_WORDS: usize = 2 * MAX_TOKENS + MAX_BYTES.div_ceil(4);
const WORK_WORDS: usize = 2 * MAX_TOKENS.next_power_of_two() + 2 * MAX_TOKENS;

// diff.slang reserves 21 bits for a one-based token index, 15 for a file
// index, and uses u32 byte offsets and sums.
const _: () = {
	assert!(MAX_TOKENS <= 1 << 20);
	assert!(MAX_PAIRS <= 1 << 15);
	assert!(MAX_BYTES <= u32::MAX as usize);
};

struct Cache {
	scheduled: bool,
	device:    OnceCell<Option<Compute>>,
}

static DEVICE: Mutex<Cache> = Mutex::new(Cache { scheduled: false, device: OnceCell::new() });

fn create() -> Option<Compute> {
	// SAFETY: CODE is the embedded SPIR-V 1.3 module compiled from diff.slang,
	// not caller-supplied code. Both named compute entries use set 0's four
	// u32 storage buffers and the first three words of the push constant range.
	unsafe {
		Compute::new([DATA_WORDS, WORK_WORDS, MAX_PAIRS, DATA_WORDS], &CODE, &[
			c"matchTokens",
			c"sumMatches",
		])
	}
	.ok()
}

pub(super) fn try_match<T: TextToken + ?Sized>(
	pairs: &[LinePair<'_, T>],
	mode: BatchMode,
	device: Device,
) -> Option<Vec<Matched>> {
	if pairs.len() > MAX_PAIRS {
		return None;
	}
	let tokens = pairs
		.iter()
		.try_fold(0usize, |total, (old, new)| total.checked_add(old.len())?.checked_add(new.len()))?;
	if tokens == 0 || tokens > MAX_TOKENS {
		return None;
	}

	let mut cache = match device {
		Device::Cpu => return None,
		Device::Vulkan => {
			let cache = DEVICE.lock().ok()?;
			// A forced request may beat the background thread to the lock.
			cache.device.get_or_init(create);
			cache
		},
		Device::Auto => {
			let mut cache = DEVICE.try_lock().ok()?;
			if cache.device.get().is_none() {
				if !cache.scheduled {
					cache.scheduled = true;
					// Spawn failure leaves Auto on CPU without retrying every batch.
					let _ = thread::Builder::new().spawn(|| {
						if let Ok(cache) = DEVICE.lock() {
							cache.device.get_or_init(create);
						}
					});
				}
				return None;
			}
			cache
		},
	};
	let cached = cache.device.get_mut()?;
	let gpu = cached.as_mut()?;
	let words = pack(gpu.io_mut(), pairs, tokens)?;
	if submit(gpu, words, tokens, pairs.len(), mode).is_err() {
		// Never reuse a failed recording or a potentially in-flight mapping.
		*cached = None;
		return None;
	}
	// A probe budget miss is input-specific, not a device failure.
	decode(gpu.io(), pairs, tokens, mode)
}

fn pack<T: TextToken + ?Sized>(
	io: &mut [u32],
	pairs: &[LinePair<'_, T>],
	tokens: usize,
) -> Option<usize> {
	let header = 2 * tokens;
	let (records, words) = io.split_at_mut_checked(header)?;
	let words = words.get_mut(..MAX_BYTES.div_ceil(4))?;
	// SAFETY: this is an exclusive, initialized u32 mapping, large enough
	// for MAX_BYTES. u8 has no alignment or bit-pattern restrictions. The
	// module is little-endian only, as required by readChunk in diff.slang.
	let bytes = unsafe { slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), MAX_BYTES) };
	let mut records = records.as_chunks_mut::<2>().0.iter_mut();
	let mut offset = 0usize;
	for (file, &(old, new)) in pairs.iter().enumerate() {
		for (side, lines) in [old, new].into_iter().enumerate() {
			let flags = ((side as u32) << 31) | ((file as u32) << 16);
			for line in lines {
				let src = line.bytes();
				// Bound per-lane hashing and comparison even for a single huge
				// line.
				let len = u16::try_from(src.len()).ok()?;
				let end = offset.checked_add(src.len())?;
				bytes.get_mut(offset..end)?.copy_from_slice(src);
				let record = records.next()?;
				record[0] = offset as u32;
				record[1] = flags | len as u32;
				offset = end;
			}
		}
	}
	Some(header + offset.div_ceil(4))
}

fn submit(
	gpu: &mut Compute,
	words: usize,
	tokens: usize,
	files: usize,
	mode: BatchMode,
) -> Result<()> {
	let score = mode != BatchMode::Runs;
	// At most half full. The odd probe stride visits every power-of-two slot.
	let slots = 2 * tokens.next_power_of_two();
	let mut params = [0u32; 16];
	params[0] = tokens as u32;
	params[1] = slots as u32;
	params[2] = u32::from(score);
	let groups = [params[0].div_ceil(128), 1, 1];

	gpu.begin()?;
	// SAFETY: pack wrote the records and payload into initialized IO words,
	// including an initialized (possibly partially used) final word.
	unsafe { gpu.copy(IO, 0, DATA, 0, words)? };
	gpu.clear(WORK, if score { slots + 2 * tokens } else { slots })?;
	if score {
		gpu.clear(TOTALS, files)?;
	}
	// SAFETY: try_match bounds tokens and files by the allocation plan. pack
	// checked every offset/length against the uploaded bytes. Each occupied
	// slot holds an in-range token index. Only scoring touches the cleared
	// count and total prefixes. Tail lanes never read a missing token.
	// Compute orders the upload before IO reuse and the two passes before
	// totals readback. No mapping reference survives submission.
	unsafe {
		gpu.dispatch(0, groups, &params)?;
		if score {
			gpu.dispatch(1, groups, &params)?;
			// The clear initialized every file total, even for empty files.
			gpu.copy(TOTALS, 0, IO, tokens, files)?;
		}
	}
	gpu.submit()
}

fn decode<T: TextToken + ?Sized>(
	io: &[u32],
	pairs: &[LinePair<'_, T>],
	tokens: usize,
	mode: BatchMode,
) -> Option<Vec<Matched>> {
	let (owners, totals) = io.split_at_checked(tokens)?;
	let mut result = Vec::with_capacity(pairs.len());
	let mut base = 0usize;
	for (file, &(old, new)) in pairs.iter().enumerate() {
		let end = base.checked_add(old.len())?.checked_add(new.len())?;
		let roots = owners.get(base..end)?;
		let sides = [old, new];
		let index = |i: usize| {
			if i < old.len() {
				(0, i)
			} else {
				(1, i - old.len())
			}
		};
		let mut ids = if mode == BatchMode::Similarity {
			[Vec::new(), Vec::new()]
		} else {
			[vec![u32::MAX; old.len()], vec![u32::MAX; new.len()]]
		};
		let mut next = 0u32;
		let mut old_id_count = 0;
		let mut sizes = [0usize; 2];
		for (i, &raw) in roots.iter().enumerate() {
			let root = (raw as usize).checked_sub(base)?;
			let (side, pos) = index(i);
			let (owner, slot) = index(root);
			let token = sides[side][pos];
			// Reject the probe sentinel, cross-file references, non-roots and
			// false matches before trusting a GPU-derived index or sharing an ID.
			if root != i && (roots.get(root)? != &raw || token != sides[owner][slot]) {
				return None;
			}
			if mode != BatchMode::Runs {
				sizes[side] = sizes[side].checked_add(token.bytes().len())?;
			}
			if mode == BatchMode::Similarity {
				continue;
			}
			// A root always points to itself. Its output slot doubles as the
			// remap table even when a later (possibly new-side) token won CAS.
			let id = &mut ids[owner][slot];
			if *id == u32::MAX {
				*id = next;
				next += 1;
				old_id_count += usize::from(side == 0);
			}
			ids[side][pos] = *id;
		}
		let shared_bytes = if mode == BatchMode::Runs {
			0
		} else {
			*totals.get(file)? as usize
		};
		if shared_bytes > sizes[0].min(sizes[1]) {
			return None;
		}
		let [old, new] = ids;
		result.push(Matched { old, new, old_id_count, shared_bytes });
		base = end;
	}
	Some(result)
}

#[cfg(test)]
mod tests {
	use super::{BatchMode, LinePair, decode};

	#[test]
	fn later_winners_preserve_old_first_ids_and_invalid_matches_force_cpu() {
		let pairs: [LinePair<'_, str>; 2] = [(&["x", "x\0", "x"], &["y", "x"]), (&["x"], &["x"])];
		// Both new-side copies of x win their file's race. The final two
		// words are the shared byte counts, not token references.
		let output = [4, 1, 4, 3, 4, 6, 6, 1, 1];
		let matched = decode(&output, &pairs, 7, BatchMode::Both).unwrap();
		assert_eq!(matched[0].old, [0, 1, 0]);
		assert_eq!(matched[0].new, [2, 0]);
		assert_eq!(matched[0].old_id_count, 2);
		assert_eq!(matched[1].old, [0]);
		assert_eq!(matched[1].new, [0]);

		let runs = decode(&output[..7], &pairs, 7, BatchMode::Runs).unwrap();
		let scores = decode(&output, &pairs, 7, BatchMode::Similarity).unwrap();
		for ((run, score), both) in runs.iter().zip(&scores).zip(&matched) {
			assert_eq!(run.old, both.old);
			assert_eq!(run.new, both.new);
			assert_eq!(run.old_id_count, both.old_id_count);
			assert_eq!(run.shared_bytes, 0);
			assert!(score.old.is_empty() && score.new.is_empty());
			assert_eq!(score.old_id_count, 0);
			assert_eq!(score.shared_bytes, 1);
			assert_eq!(score.shared_bytes, both.shared_bytes);
		}

		for (index, owner) in [
			(1, 4),        // x with a trailing NUL is distinct
			(0, 6),        // same bytes, following file
			(5, 4),        // same bytes, preceding file
			(0, 2),        // indirect reference
			(2, u32::MAX), // probe exhaustion
		] {
			let mut invalid = output;
			invalid[index] = owner;
			for mode in [BatchMode::Runs, BatchMode::Similarity, BatchMode::Both] {
				assert!(decode(&invalid, &pairs, 7, mode).is_none());
			}
		}
	}
}
