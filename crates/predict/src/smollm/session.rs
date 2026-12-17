//! KV-cache bookkeeping between the decoder and the search.
//!
//! The cache holds one token sequence: head (BOS + preamble + recent-prompt
//! memory), then the current word's context, then the search path being
//! scored. Each request re-uses the longest common prefix with what is cached,
//! so the head is computed once per memory change, the context once per word,
//! and every search node once per word (memoized by token path). When the
//! search jumps to another branch, the branch's tokens are put back from
//! per-node KV snapshots instead of being re-scored, so a node costs exactly
//! one single-token forward.

use std::{collections::HashMap, sync::Arc};

use super::{
	config::{Decoder, KvRow},
	search::{Row, Rows},
};

pub struct Session {
	model:    Box<dyn Decoder>,
	/// Token ids backing the KV cache (always `model.len()` long).
	cached:   Vec<u32>,
	head:     Vec<u32>,
	/// Head plus the current word's context.
	prefix:   Vec<u32>,
	/// Next-token log-probs by search path, for the current context.
	memo:     HashMap<Vec<u32>, Row>,
	/// KV of each search path's last token, for the current context.
	kv:       HashMap<Vec<u32>, KvRow>,
	/// Row after the head alone: the root for a prompt's first word.
	head_row: Option<Row>,
	vocab:    usize,
}

impl Session {
	pub fn new(model: Box<dyn Decoder>) -> Self {
		let vocab = model.vocab_size();
		Self {
			model,
			cached: Vec::new(),
			head: Vec::new(),
			prefix: Vec::new(),
			memo: HashMap::new(),
			kv: HashMap::new(),
			head_row: None,
			vocab,
		}
	}

	/// Replace the head; the cached rows of the old one are dropped.
	pub fn set_head(&mut self, head: Vec<u32>) {
		if head != self.head {
			self.head = head;
			self.head_row = None;
		}
		self.prefix.clear();
		self.memo.clear();
		self.kv.clear();
	}

	/// Start a new word. An exact one-token extension can reuse a row
	/// already scored by the last word's search.
	///
	/// # Errors
	/// Propagates model failures.
	pub fn set_context(&mut self, context: &[u32]) -> anyhow::Result<()> {
		let promoted = self.promote(context);
		self.memo.clear();
		self.kv.clear();
		if let Some(root) = promoted? {
			self.memo.insert(Vec::new(), root);
			return Ok(());
		}
		self.prefix.clear();
		self.prefix.extend_from_slice(&self.head);
		self.prefix.extend_from_slice(context);
		self.row(&[]).map(drop)
	}

	fn promote(&mut self, context: &[u32]) -> anyhow::Result<Option<Row>> {
		let Some((&token, previous)) = context.split_last() else {
			return Ok(None);
		};
		let at = self.prefix.len();
		// set_head invalidates the prefix and all paths. A scored path
		// always leaves at least its first token cached unless scoring failed.
		if self.cached.len() <= at || self.prefix.get(self.head.len()..) != Some(previous) {
			return Ok(None);
		}
		let Some(row) = self.memo.remove(&[token][..]) else {
			return Ok(None);
		};
		// A longer forward can also populate [token], but its arithmetic
		// need not match the single-token forward_root it would replace.
		if row.is_batched() {
			return Ok(None);
		}
		if self.cached[at] != token {
			if !self.restore(at, &[token])? {
				return Ok(None);
			}
			self.cached[at] = token;
		} else if self.cached.len() > at + 1 {
			self.model.truncate(at + 1);
		}
		self.cached.truncate(at + 1);
		self.prefix.push(token);
		Ok(Some(row))
	}

	/// Forget every cached row and KV entry (after a model error).
	pub fn reset(&mut self) {
		self.model.truncate(0);
		self.cached.clear();
		self.memo.clear();
		self.kv.clear();
		self.prefix.clear();
		self.head_row = None;
	}

	/// Score the staged suffix of `cached`, keeping rows from `keep` on.
	fn extend(&mut self, from: usize, end: usize, keep: usize) -> anyhow::Result<Vec<f32>> {
		self.model.truncate(from);
		let tokens = &self.cached[from..end];
		let result = if end <= self.prefix.len() {
			self.model.forward_root(tokens, keep - from)
		} else {
			self.model.forward(tokens, keep - from)
		};
		if result.is_err() {
			self.cached.clear();
		}
		result
	}

	/// Re-enter a scored branch if its last token has a KV snapshot.
	fn restore(&mut self, at: usize, path: &[u32]) -> anyhow::Result<bool> {
		let Some(row) = self.kv.get(path) else {
			return Ok(false);
		};
		if let Err(error) = self.model.restore(at, row) {
			self.cached.clear();
			return Err(error);
		}
		Ok(true)
	}

	fn score(&mut self, path: &[u32]) -> anyhow::Result<()> {
		let base = self.prefix.len();
		let end = base + path.len();
		let common = self
			.cached
			.iter()
			.zip(self.prefix.iter().chain(path))
			.take_while(|(a, b)| a == b)
			.count();
		// Stage the requested suffix in place. A failed forward or restore
		// invalidates the entire sequence.
		self.cached.truncate(common);
		if common < base {
			self.cached.extend_from_slice(&self.prefix[common..]);
		}
		self
			.cached
			.extend_from_slice(&path[common.saturating_sub(base)..]);
		// A fully cached sequence still needs its last token re-scored.
		let mut from = common.min(end - 1);
		let head = self.head.len();
		if from < head {
			// Score the head alone so its last row can root every prompt-first
			// word until the memory changes again.
			self.head_row = Some(Row::new(self.extend(from, head, head - 1)?));
			if end == head {
				return Ok(());
			}
			from = head;
		}
		// Re-enter the branch: restore path tokens from their snapshots.
		while from + 1 < end && from >= base && self.restore(from, &path[..=from - base])? {
			from += 1;
		}
		let keep = from.max(base - 1);
		let rows = self.extend(from, end, keep)?;
		if !path.is_empty() {
			self.kv.insert(path.to_vec(), self.model.last_kv()?);
		}
		if rows.len() == self.vocab {
			self.memo.insert(path.to_vec(), Row::new(rows));
		} else {
			let rows = Arc::new(rows);
			for k in 0..rows.len() / self.vocab {
				let start = k * self.vocab;
				let row = Row::shared(Arc::clone(&rows), start..start + self.vocab);
				self.memo.insert(path[..keep + k + 1 - base].to_vec(), row);
			}
		}
		Ok(())
	}
}

impl Rows for Session {
	fn row(&mut self, path: &[u32]) -> anyhow::Result<&mut Row> {
		if path.is_empty() && self.prefix.len() == self.head.len() {
			if self.head_row.is_none() {
				self.score(path)?;
			}
			self.head_row.as_mut()
		} else {
			if !self.memo.contains_key(path) {
				self.score(path)?;
			}
			self.memo.get_mut(path)
		}
		.ok_or_else(|| anyhow::anyhow!("decoder returned no rows"))
	}
}

#[cfg(test)]
pub(super) mod tests {
	use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

	use super::{
		super::{
			cpu::{CpuLlama, tests::random},
			search::{SearchParams, TokenIndex, complete_nbest},
		},
		*,
	};

	const TEXTS: &[&str] = &[".", " fix", " bug", " build", "s", " code"];

	struct CountingDecoder {
		model: CpuLlama,
		calls: Arc<AtomicUsize>,
	}

	impl Decoder for CountingDecoder {
		fn vocab_size(&self) -> usize {
			self.model.vocab_size()
		}

		fn truncate(&mut self, len: usize) {
			self.model.truncate(len);
		}

		fn last_kv(&self) -> anyhow::Result<KvRow> {
			self.model.last_kv()
		}

		fn restore(&mut self, at: usize, row: &KvRow) -> anyhow::Result<()> {
			self.model.restore(at, row)
		}

		fn forward(&mut self, tokens: &[u32], keep_from: usize) -> anyhow::Result<Vec<f32>> {
			self.calls.fetch_add(1, Relaxed);
			self.model.forward(tokens, keep_from)
		}
	}

	fn counted_session() -> (Session, Arc<AtomicUsize>) {
		let calls = Arc::new(AtomicUsize::new(0));
		let mut session = Session::new(Box::new(CountingDecoder {
			model: random(TEXTS.len(), 3),
			calls: Arc::clone(&calls),
		}));
		session.set_head(vec![0]);
		(session, calls)
	}

	#[test]
	fn promoted_active_and_sibling_rows_save_one_forward_and_match_fresh_search() {
		let index = TokenIndex::new(Arc::new(TEXTS.iter().collect()), TEXTS.len(), |_| true);
		let params = SearchParams { max_chars: 2, ..SearchParams::default() };
		let (mut fresh, baseline) = counted_session();
		fresh.set_context(&[5]).expect("initial");
		let start = baseline.load(Relaxed);
		fresh.set_context(&[5, 1]).expect("unscored extension");
		let expected = complete_nbest(&index, params, " b", 2, &mut fresh).expect("fresh search");
		assert_eq!(expected.len(), 2);
		let cost = baseline.load(Relaxed) - start;

		let (mut session, calls) = counted_session();
		// End on the candidate itself, below it, or on a sibling.
		for path in [&[1][..], &[1, 4], &[2]] {
			session.set_context(&[5]).expect("initial");
			let first = complete_nbest(&index, params, " f", 1, &mut session).expect("first search");
			assert_eq!(first[0].0, "ix");
			session.row(path).expect("active branch");
			let before = calls.load(Relaxed);
			session.set_context(&[5, 1]).expect("promote");
			assert_eq!(
				session.row(&[]).expect("root").scores(),
				fresh.row(&[]).expect("fresh").scores()
			);
			assert_eq!(calls.load(Relaxed), before, "path {path:?}");
			let actual = complete_nbest(&index, params, " b", 2, &mut session).expect("next search");
			assert_eq!(actual, expected, "path {path:?}");
			assert_eq!(calls.load(Relaxed) - before, cost - 1);
			assert_eq!(
				session.row(&[2]).expect("child").scores(),
				fresh.row(&[2]).expect("fresh").scores()
			);
		}
	}

	#[test]
	fn promotion_requires_the_exact_prefix_and_a_single_token_forward() {
		let (mut session, calls) = counted_session();
		for (path, next) in [
			(&[1, 4][..], &[5, 2, 1][..]), // first row of a batch
			(&[1], &[2, 4, 1]),            // window slid
			(&[1], &[5, 2, 4]),            // another token
			(&[1, 4], &[5, 2, 1, 4]),      // two-token extension
		] {
			session.set_context(&[5, 2]).expect("initial");
			session.row(path).expect("candidate");
			let before = calls.load(Relaxed);
			session.set_context(next).expect("rescore");
			assert_eq!(calls.load(Relaxed), before + 1, "path {path:?}, next {next:?}");
		}
		session.set_context(&[5]).expect("initial");
		session.row(&[1]).expect("candidate");
		let before = calls.load(Relaxed);
		session.set_head(vec![3]);
		session.set_context(&[5, 1]).expect("new head and context");
		assert_eq!(calls.load(Relaxed), before + 2);
	}

	#[test]
	fn failed_sibling_restore_propagates_and_reset_rescores() {
		let (mut session, calls) = counted_session();
		session.set_context(&[5]).expect("initial");
		session.row(&[1]).expect("candidate");
		session.row(&[2]).expect("sibling");
		// Losing the device cache makes restore at a nonzero offset fail.
		session.model.truncate(0);
		let before = calls.load(Relaxed);
		assert!(session.set_context(&[5, 1]).is_err());
		assert_eq!(calls.load(Relaxed), before);
		session.reset();
		session.set_context(&[5, 1]).expect("fresh after reset");
		assert_eq!(calls.load(Relaxed), before + 2);
	}

	/// Drive a session through words, branches, and head changes, checking
	/// every row against a fresh full pass of `reference`.
	pub fn rows_match_fresh_scoring(
		decoder: Box<dyn Decoder>,
		mut reference: Box<dyn Decoder>,
		tolerance: f32,
	) {
		let mut session = Session::new(decoder);
		let mut expect = |tokens: &[u32]| {
			reference.truncate(0);
			reference.forward(tokens, tokens.len() - 1).expect("fresh")
		};
		let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance);

		session.set_head(vec![0, 5, 6]);
		session.set_context(&[7, 8]).expect("context");
		let deep = session.row(&[1, 2]).expect("deep");
		assert!(close(deep.scores(), &expect(&[0, 5, 6, 7, 8, 1, 2])));
		// Sibling path: the cache is cut back to the shared prefix.
		let sibling = session.row(&[3]).expect("sibling");
		assert!(close(sibling.scores(), &expect(&[0, 5, 6, 7, 8, 3])));
		// Branch re-entry: [3]'s KV comes back from its snapshot.
		let first = session.row(&[1]).expect("other branch");
		assert!(close(first.scores(), &expect(&[0, 5, 6, 7, 8, 1])));
		let reentered = session.row(&[3, 4]).expect("re-entered branch");
		assert!(close(reentered.scores(), &expect(&[0, 5, 6, 7, 8, 3, 4])));
		let deeper = session.row(&[3, 4, 9]).expect("deeper");
		assert!(close(deeper.scores(), &expect(&[0, 5, 6, 7, 8, 3, 4, 9])));
		session.row(&[5]).expect("sibling before deep replay");
		let replay = session.row(&[3, 4, 9, 2]).expect("three restored tokens");
		assert!(close(replay.scores(), &expect(&[0, 5, 6, 7, 8, 3, 4, 9, 2])));
		// Next word: context grows past the old path.
		session.set_context(&[7, 8, 1, 9]).expect("next word");
		let root = session.row(&[]).expect("root");
		assert!(close(root.scores(), &expect(&[0, 5, 6, 7, 8, 1, 9])));
		// Prompt-first word (empty context) after a memory change.
		session.set_head(vec![0, 4]);
		session.set_context(&[]).expect("empty context");
		assert!(close(session.row(&[]).expect("head root").scores(), &expect(&[0, 4])));
		session.set_context(&[10]).expect("context after head");
		session.set_context(&[]).expect("empty context again");
		assert!(close(session.row(&[2]).expect("path").scores(), &expect(&[0, 4, 2])));
		// Promote a sibling from the head, then trim an active branch.
		// Score a child after each promotion to exercise the backend's KV.
		session.row(&[3]).expect("other branch");
		session.set_context(&[2]).expect("promote sibling");
		assert!(close(session.row(&[3]).expect("child").scores(), &expect(&[0, 4, 2, 3])));
		session.row(&[3, 4]).expect("descendant");
		session.set_context(&[2, 3]).expect("promote active");
		assert!(close(session.row(&[5]).expect("child").scores(), &expect(&[0, 4, 2, 3, 5])));
	}

	#[test]
	fn cpu_rows_match_fresh_scoring_across_words_branches_and_heads() {
		rows_match_fresh_scoring(Box::new(random(12, 3)), Box::new(random(12, 3)), 1e-4);
	}
}
