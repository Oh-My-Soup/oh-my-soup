use std::{convert::identity, hash::Hash, mem::size_of_val, slice};

use super::{
	Device, MAX_BYTES, MAX_PAIRS, MAX_TOKENS, Matched, Run, common_prefix_by, dense_runs, device,
	intern_by, one_sided_runs,
};

/// A token whose byte representation compares equal exactly when the tokens do.
/// Line terminators, if present, are part of the token and the similarity
/// weight.
pub trait TextToken: Eq + Hash {
	/// Borrow the complete token, without transcoding or normalization.
	fn bytes(&self) -> &[u8];
}

impl TextToken for str {
	fn bytes(&self) -> &[u8] {
		self.as_bytes()
	}
}

impl TextToken for [u8] {
	fn bytes(&self) -> &[u8] {
		self
	}
}

impl TextToken for [u16] {
	fn bytes(&self) -> &[u8] {
		// SAFETY: u16 has no padding, every byte is initialized, and the
		// read-only view covers the same allocation and borrows it for 'self.
		unsafe { slice::from_raw_parts(self.as_ptr().cast(), size_of_val(self)) }
	}
}

/// Borrowed old and new line tokens for one independent file comparison.
pub type LinePair<'a, T> = (&'a [&'a T], &'a [&'a T]);

/// Select the work to perform for each file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchMode {
	/// Compute only the ordered edit script.
	Runs,
	/// Compute only byte-weighted multiset similarity, without running Myers.
	Similarity,
	/// Compute both outputs from the same token ids.
	Both,
}

/// Outputs for one file, in the order supplied to [`diff_batch`].
#[derive(Debug, Default, PartialEq)]
pub struct BatchResult {
	/// Empty when only similarity was requested.
	pub runs:        Vec<Run>,
	/// Twice the shared byte count divided by the combined byte count. Each
	/// occurrence matches at most once, regardless of order. Two empty inputs
	/// score 1.0. This is not Git's rename score.
	pub similarity:  Option<f64>,
	/// True only if Vulkan supplied the exact token matches for this file.
	pub used_vulkan: bool,
}

// Apply these thresholds to the unmatched tails of one submission. Long
// lines increase transfer costs without increasing the number of matches.
const AUTO_MIN_TOKENS: usize = 64 * 1024;
const AUTO_MIN_BYTES: usize = 2 << 20;
const AUTO_MAX_MEAN_BYTES: usize = 192;

const fn auto_eligible(tokens: usize, bytes: usize) -> bool {
	tokens >= AUTO_MIN_TOKENS && bytes >= AUTO_MIN_BYTES && bytes <= tokens * AUTO_MAX_MEAN_BYTES
}

fn dispatch<T: TextToken + ?Sized>(
	pairs: &[LinePair<'_, T>],
	mode: BatchMode,
	device: Device,
	tokens: usize,
	bytes: usize,
) -> Option<Vec<Matched>> {
	if pairs.is_empty()
		|| device == Device::Cpu
		|| (device == Device::Auto && !auto_eligible(tokens, bytes))
	{
		return None;
	}
	#[cfg(all(any(target_os = "windows", target_os = "linux"), target_endian = "little"))]
	{
		crate::gpu::try_match(pairs, mode, device)
	}
	#[cfg(not(all(any(target_os = "windows", target_os = "linux"), target_endian = "little")))]
	{
		let _ = mode;
		None
	}
}

fn byte_len<T: TextToken + ?Sized>(tokens: &[&T]) -> u64 {
	tokens.iter().map(|token| token.bytes().len() as u64).sum()
}

fn shared_bytes<T: TextToken + ?Sized>(
	old: &[u32],
	new: &[u32],
	old_id_count: usize,
	new_tokens: &[&T],
) -> u64 {
	let mut remaining = vec![0_usize; old_id_count];
	for &id in old {
		remaining[id as usize] += 1;
	}
	let mut shared = 0;
	for (&id, token) in new.iter().zip(new_tokens) {
		if let Some(count) = remaining.get_mut(id as usize)
			&& *count != 0
		{
			*count -= 1;
			shared += token.bytes().len() as u64;
		}
	}
	shared
}

/// The equal prefix is already matched, for both Myers and the multiset score.
/// Only the two remaining token slices need a dictionary or GPU storage.
struct Seed {
	prefix:       usize,
	prefix_bytes: u64,
	tail_bytes:   u64,
}

impl Seed {
	fn split<T: TextToken + ?Sized>(
		(old, new): LinePair<'_, T>,
		mode: BatchMode,
		device: Device,
		single: bool,
	) -> (Self, LinePair<'_, T>, bool) {
		let prefix = common_prefix_by(old, new, identity);
		let (common, old) = old.split_at(prefix);
		let new = &new[prefix..];
		let tokens = old.len() + new.len();
		let mut candidate = device != Device::Cpu
			&& !old.is_empty()
			&& !new.is_empty()
			&& tokens <= MAX_TOKENS
			&& (!single || device == Device::Vulkan || tokens >= AUTO_MIN_TOKENS);
		let score = mode != BatchMode::Runs;
		let prefix_bytes = if score { byte_len(common) } else { 0 };
		let tail_bytes = if candidate {
			// The packed GPU descriptor stores the length in bytes in a u16.
			// Keep summing for similarity even if this pair cannot be packed.
			let mut bytes = 0;
			for token in old.iter().chain(new) {
				let len = token.bytes().len();
				candidate &= u16::try_from(len).is_ok();
				bytes += len as u64;
			}
			bytes
		} else if score {
			byte_len(old) + byte_len(new)
		} else {
			0
		};
		let seed = Self { prefix, prefix_bytes, tail_bytes };
		(seed, (old, new), candidate && tail_bytes <= MAX_BYTES as u64)
	}

	fn finish<T: TextToken + ?Sized>(
		self,
		(old, new): LinePair<'_, T>,
		mode: BatchMode,
		matched: Option<Matched>,
	) -> BatchResult {
		let used_vulkan = matched.is_some();
		let want_runs = mode != BatchMode::Similarity;
		let (runs, shared) = if old.is_empty() || new.is_empty() {
			let runs = if want_runs {
				one_sided_runs(old.len(), new.len(), self.prefix)
			} else {
				Vec::new()
			};
			(runs, 0)
		} else {
			let (a, b, count, shared) = if let Some(m) = matched {
				(m.old, m.new, m.old_id_count, m.shared_bytes as u64)
			} else {
				let (a, b, count) = intern_by(old, new, identity);
				let shared = if mode == BatchMode::Runs {
					0
				} else {
					shared_bytes(&a, &b, count, new)
				};
				(a, b, count, shared)
			};
			let runs = if want_runs {
				dense_runs(&a, &b, count, self.prefix)
			} else {
				Vec::new()
			};
			(runs, shared)
		};
		let similarity = (mode != BatchMode::Runs).then(|| {
			let total = self.prefix_bytes * 2 + self.tail_bytes;
			if total == 0 {
				1.0
			} else {
				2.0 * (self.prefix_bytes + shared) as f64 / total as f64
			}
		});
		BatchResult { runs, similarity, used_vulkan }
	}
}

fn single<T: TextToken + ?Sized>(
	pair: LinePair<'_, T>,
	mode: BatchMode,
	device: Device,
) -> BatchResult {
	let (seed, tail, candidate) = Seed::split(pair, mode, device, true);
	let matched = if candidate {
		dispatch(&[tail], mode, device, tail.0.len() + tail.1.len(), seed.tail_bytes as usize)
			.and_then(|mut files| files.pop())
	} else {
		None
	};
	seed.finish(tail, mode, matched)
}

/// Myers runs over pre-split text, with the same tie-breaking as
/// [`crate::diff_line_tokens`] and optional Vulkan token matching.
pub fn diff_text_tokens<T: TextToken + ?Sized>(old: &[&T], new: &[&T]) -> Vec<Run> {
	single((old, new), BatchMode::Runs, device()).runs
}

/// Compare independent files, sharing bounded Vulkan submissions where
/// eligible. A file that cannot be offloaded uses the same exact CPU alignment
/// and score.
pub fn diff_batch<T: TextToken + ?Sized>(
	pairs: &[LinePair<'_, T>],
	mode: BatchMode,
) -> Vec<BatchResult> {
	batch_on(pairs, mode, device())
}

// Reject small batches using slice lengths alone, before allocating dispatch
// buffers or walking tokens to measure the unmatched tails.
fn may_reach_auto_minimum<T: ?Sized>(pairs: &[LinePair<'_, T>]) -> bool {
	let mut tokens = 0;
	for &(old, new) in pairs {
		if !old.is_empty() && !new.is_empty() {
			tokens += old.len() + new.len();
			if tokens >= AUTO_MIN_TOKENS {
				return true;
			}
		}
	}
	false
}

fn batch_on<T: TextToken + ?Sized>(
	pairs: &[LinePair<'_, T>],
	mode: BatchMode,
	device: Device,
) -> Vec<BatchResult> {
	if let [pair] = pairs {
		return vec![single(*pair, mode, device)];
	}
	if device == Device::Cpu || (device == Device::Auto && !may_reach_auto_minimum(pairs)) {
		return pairs
			.iter()
			.map(|&pair| single(pair, mode, Device::Cpu))
			.collect();
	}

	let mut results = Vec::with_capacity(pairs.len());
	let capacity = pairs.len().min(MAX_PAIRS);
	let mut tails = Vec::new();
	let mut pending = Vec::new();
	let mut tokens = 0;
	let mut bytes = 0;
	// Oversized and one-sided files finish immediately. Keep their neighbors
	// in the same dispatch, using result indices to restore the input order.
	let flush = |tails: &mut Vec<LinePair<'_, T>>,
	             pending: &mut Vec<(usize, Seed)>,
	             results: &mut Vec<BatchResult>,
	             tokens,
	             bytes| {
		let mut matches = dispatch(tails, mode, device, tokens, bytes)
			.into_iter()
			.flatten();
		for ((index, seed), tail) in pending.drain(..).zip(tails.drain(..)) {
			results[index] = seed.finish(tail, mode, matches.next());
		}
	};
	for &pair in pairs {
		let (seed, tail, candidate) = Seed::split(pair, mode, device, false);
		if !candidate {
			results.push(seed.finish(tail, mode, None));
			continue;
		}
		if tails.capacity() == 0 {
			tails.reserve_exact(capacity);
			pending.reserve_exact(capacity);
		}
		let count = tail.0.len() + tail.1.len();
		let size = seed.tail_bytes as usize;
		if tails.len() == MAX_PAIRS || tokens + count > MAX_TOKENS || bytes + size > MAX_BYTES {
			flush(&mut tails, &mut pending, &mut results, tokens, bytes);
			tokens = 0;
			bytes = 0;
		}
		tokens += count;
		bytes += size;
		tails.push(tail);
		pending.push((results.len(), seed));
		results.push(BatchResult::default());
	}
	flush(&mut tails, &mut pending, &mut results, tokens, bytes);
	results
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::diff_line_tokens;

	#[test]
	fn auto_requires_both_minima_and_limits_mean_line_length() {
		assert!(!auto_eligible(65_535, 2 << 20));
		assert!(!auto_eligible(65_536, (2 << 20) - 1));
		assert!(auto_eligible(65_536, 2 << 20));
		assert!(auto_eligible(65_536, 65_536 * 192));
		assert!(!auto_eligible(65_536, 65_536 * 192 + 1));
	}

	#[test]
	fn oversized_token_only_excludes_its_own_pair() {
		let oversized = "x".repeat(u16::MAX as usize + 1);
		let longest = &oversized[..u16::MAX as usize];
		let pairs: &[LinePair<'_, str>] = &[
			(&[longest, "tail"], &["a", "tail"]),
			(&["b", "tail"], &[oversized.as_str(), "tail"]),
			(&["c"], &["d", "c"]),
		];
		for mode in [BatchMode::Runs, BatchMode::Similarity, BatchMode::Both] {
			let cpu = batch_on(pairs, mode, Device::Cpu);
			let output = diff_batch(pairs, mode);
			assert_eq!(output.len(), pairs.len());
			for (index, (got, expected)) in output.iter().zip(cpu).enumerate() {
				let (_, _, eligible) = Seed::split(pairs[index], mode, Device::Vulkan, false);
				assert_eq!(eligible, index != 1);
				assert_eq!(got.used_vulkan, eligible && device() == Device::Vulkan);
				assert_eq!(got.runs, expected.runs);
				assert_eq!(got.similarity, expected.similarity);
			}
		}
	}

	#[test]
	fn multiset_score_counts_duplicate_bytes_once_and_preserves_line_endings() {
		let old = ["start\n", "a\n", "b\n", "b\n", "é"];
		let new = ["start\n", "b\n", "a\n", "a\n", "b"];
		let pairs: &[LinePair<'_, str>] = &[(&old, &new), (&[], &[]), (&old, &[]), (&old[..1], &old)];
		let expected = [20.0 / 27.0, 1.0, 0.0, 12.0 / 20.0];
		for mode in [BatchMode::Runs, BatchMode::Similarity, BatchMode::Both] {
			let output = batch_on(pairs, mode, Device::Cpu);
			assert_eq!(output.len(), pairs.len());
			for ((result, &(a, b)), score) in output.iter().zip(pairs).zip(expected) {
				assert!(!result.used_vulkan);
				assert_eq!(result.similarity, (mode != BatchMode::Runs).then_some(score));
				if mode == BatchMode::Similarity {
					assert!(result.runs.is_empty());
				} else {
					assert_eq!(result.runs, diff_line_tokens(a, b));
				}
			}
		}
		assert!(diff_batch::<str>(&[], BatchMode::Both).is_empty());
	}

	#[test]
	fn duplicate_suffix_and_file_order_survive_dispatch_boundaries() {
		let a = ["p\n", "b\n"];
		let b = ["p\n", "x\n", "b\n", "b\n"];
		let c = ["b\n", "x\n", "p\n"];
		let fixtures: &[LinePair<'_, str>] = &[(&a, &b), (&b, &c), (&[], &a), (&c, &a)];
		let pairs: Vec<_> = fixtures
			.iter()
			.copied()
			.cycle()
			.take(MAX_PAIRS * 2 + 1)
			.collect();
		let expected = batch_on(&pairs, BatchMode::Both, Device::Cpu);
		// Ordinary hosts may fall back. A forced Vulkan verification run must
		// exercise the actual matcher, not compare the CPU with itself.
		let requested = device();
		let backend = if requested == Device::Auto {
			Device::Vulkan
		} else {
			requested
		};
		let actual = batch_on(&pairs, BatchMode::Both, backend);
		assert_eq!(actual.len(), pairs.len());
		for ((got, cpu), &(old, new)) in actual.iter().zip(expected).zip(&pairs) {
			assert_eq!(got.runs, diff_line_tokens(old, new));
			assert_eq!(got.similarity, cpu.similarity);
			if old.is_empty() || requested != Device::Auto {
				assert_eq!(got.used_vulkan, !old.is_empty() && requested == Device::Vulkan);
			}
		}
	}

	#[test]
	fn utf16_matching_preserves_unpaired_surrogates_and_byte_weights() {
		let old: &[&[u16]] = &[&[0xd800, 10], &[0xd801, 10], &[10]];
		let new: &[&[u16]] = &[&[10], &[0xd800, 10], &[0xd801]];
		let result = &diff_batch(&[(old, new)], BatchMode::Both)[0];
		assert_eq!(result.runs, diff_line_tokens(old, new));
		assert_eq!(result.similarity, Some(12.0 / 18.0));
	}

	#[test]
	fn oversized_file_falls_back_without_counting_equal_prefix_against_capacity() {
		let line = [0_u8; 8192];
		let mut old = vec![line.as_slice(); MAX_BYTES / line.len()];
		let mut new = old.clone();
		old.push(b"a\0");
		new.push(b"b\0");
		let pairs: &[LinePair<'_, [u8]>] = &[(&old, &[b"z"]), (&old, &new)];
		let output = batch_on(pairs, BatchMode::Both, device());
		assert!(!output[0].used_vulkan);
		assert_eq!(output[0].similarity, Some(0.0));
		assert_eq!(output[0].runs, [
			Run { count: old.len() as u32, added: false, removed: true },
			Run { count: 1, added: true, removed: false },
		]);
		assert_eq!(output[1].runs, diff_line_tokens(&old, &new));
		assert_eq!(output[1].similarity, Some(MAX_BYTES as f64 / (MAX_BYTES + 2) as f64));
		if device() == Device::Vulkan {
			assert!(output[1].used_vulkan);
		}
	}
}
