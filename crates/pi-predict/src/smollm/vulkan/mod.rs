//! `SmolLM2` on Vulkan. Upload one packed model and reuse the same dispatch
//! sequence and activation storage for prefill and single-token decoding.

mod gpu;

use std::io::{Read, Seek};

use anyhow::{Context, ensure};
#[cfg(test)]
pub(super) use gpu::Unavailable;
use gpu::{Gpu, Kernel, Pass};

use super::{
	config::{Decoder, KvRow, LlamaConfig, LlamaWeights, Proj},
	gguf::{Q8_BLOCK, Q8Blocks},
};

const CHUNK: usize = 32;

/// Buffer lengths and scratch offsets in 32-bit words. Vulkan's storage
/// buffer range limit is a `u32` byte count; host slices must fit `isize`.
struct Layout {
	weight_words:  usize,
	scratch_words: usize,
	kv_words:      usize,
	io_words:      usize,
	stride:        u32,
	tmp:           u32,
	fused:         u32,
	scores:        u32,
}

fn words(count: u64) -> anyhow::Result<u32> {
	let limit = (u32::MAX as u64).min(isize::MAX as u64) / 4;
	ensure!(count <= limit, "Vulkan buffer too large: {count} words");
	Ok(count as u32)
}

impl Layout {
	fn new(c: &LlamaConfig) -> anyhow::Result<Self> {
		// LlamaWeights already checked head divisibility and Q8 alignment.
		// Stay within Vulkan's guaranteed dispatch count on each axis. These
		// bounds also keep the intermediate shape products below u64::MAX.
		const GROUPS: usize = 65_535;
		ensure!((1..=128).contains(&c.head_dim()), "unsupported Vulkan head dimension");
		ensure!(
			c.num_attention_heads <= GROUPS
				&& (1..=2 * GROUPS).contains(&c.intermediate_size)
				&& (1..=4 * GROUPS).contains(&c.vocab_size),
			"unsupported Vulkan dispatch dimensions"
		);
		let layers = u32::try_from(c.num_hidden_layers)? as u64;
		let positions = u32::try_from(c.max_position_embeddings)? as u64;
		ensure!(layers > 0 && positions > 0, "empty Vulkan model or context");
		let (hidden, inter, vocab) =
			(c.hidden_size as u64, c.intermediate_size as u64, c.vocab_size as u64);
		let dim = c.head_dim() as u64;
		let kv = c.num_key_value_heads as u64 * dim;
		let qkv = hidden + 2 * kv;
		ensure!(qkv <= 4 * GROUPS as u64, "Vulkan QKV projection too wide");
		let stride = words(2 * kv * layers)?;
		let batch = positions.min(CHUNK as u64);

		let matrix = |rows: u64, cols: u64| rows * (cols / Q8_BLOCK as u64) * 9;
		let layer = words(
			2 * hidden
				+ matrix(qkv, hidden)
				+ matrix(hidden, hidden)
				+ matrix(2 * inter, hidden)
				+ matrix(hidden, inter),
		)?;
		let weights = matrix(vocab, hidden) + hidden + positions * dim + layers * layer as u64;

		// Residual at zero, then a temporary (norm, attention or SiLU output).
		// The gate/up projection reuses the dead QKV and attention scores.
		let tmp = batch * hidden;
		let fused = tmp + batch * hidden.max(inter);
		let scores = fused + batch * qkv;
		let attention = scores + batch * c.num_attention_heads as u64 * positions;
		Ok(Self {
			weight_words: words(weights)? as usize,
			scratch_words: words(attention.max(fused + batch * 2 * inter))? as usize,
			kv_words: words(positions * stride as u64)? as usize,
			// Uploads reserve CHUNK ids before staged restores. After embed,
			// the same IO holds the kept logits and optional final KV row.
			io_words: words((batch * vocab).max(CHUNK as u64) + stride as u64)? as usize,
			stride,
			tmp: tmp as u32,
			fused: fused as u32,
			scores: scores as u32,
		})
	}
}

/// Append each tensor directly to its final place in the upload buffer.
struct Packed(Vec<u32>);

impl Packed {
	fn dense(&mut self, values: &[f32]) -> u32 {
		let offset = self.0.len();
		self.0.extend(values.iter().copied().map(f32::to_bits));
		offset as u32
	}

	fn matrix(&mut self, matrix: &Q8Blocks) -> u32 {
		let offset = self.0.len();
		for (scale, quants) in matrix.blocks() {
			self.0.push(scale.to_bits());
			self.0.extend(
				quants
					.as_chunks::<4>()
					.0
					.iter()
					.map(|word| u32::from_le_bytes(word.map(i8::cast_unsigned))),
			);
		}
		offset as u32
	}
}

fn pass(kernel: Kernel, groups: u32, args: &[u32]) -> Pass {
	let mut params = [0; 16];
	params[..args.len()].copy_from_slice(args);
	Pass { kernel, groups: [groups, 1, 1], params }
}

// Project's output modes: overwrite scratch, add to the residual, or write IO.
const WRITE: u32 = 0;
const ADD: u32 = 1;
const LOGITS: u32 = 2;

fn project(src: u32, weight: u32, dst: u32, cols: u32, rows: u32, mode: u32) -> Pass {
	pass(Kernel::Project, rows.div_ceil(4), &[src, weight, dst, cols, rows, mode])
}

/// Build the passes once, as the corresponding weight offsets become known.
fn record(
	weights: &mut LlamaWeights<impl Read + Seek>,
	layout: &Layout,
	packed: &mut Packed,
) -> anyhow::Result<Vec<Pass>> {
	let c = weights.config();
	let layers = c.num_hidden_layers;
	let hidden = c.hidden_size as u32;
	let inter = c.intermediate_size as u32;
	let vocab = c.vocab_size as u32;
	let dim = c.head_dim() as u32;
	let kv = c.num_key_value_heads as u32 * dim;
	let positions = c.max_position_embeddings as u32;
	let eps = (c.rms_norm_eps as f32).to_bits();
	let (cos, sin) = {
		let (cos, sin) = c.rope_tables();
		(packed.dense(&cos), packed.dense(&sin))
	};
	let (tmp, fused, scores, stride) = (layout.tmp, layout.fused, layout.scores, layout.stride);
	let norm = |gain| pass(Kernel::Norm, 1, &[0, gain, tmp, hidden, eps]);
	let embed = packed.matrix(&weights.embedding()?);
	let mut passes = Vec::with_capacity(4 + 9 * layers);
	passes.push(pass(Kernel::Embed, hidden.div_ceil(128), &[embed, 0, hidden]));
	for index in 0..layers {
		let base = index as u32 * 2 * kv;
		let (attn, mlp) = weights.norms(index)?;
		let qkv = packed.matrix(&weights.stacked(index, &[Proj::Q, Proj::K, Proj::V])?);
		let out = packed.matrix(&weights.stacked(index, &[Proj::Out])?);
		let gate_up = packed.matrix(&weights.stacked(index, &[Proj::Gate, Proj::Up])?);
		let down = packed.matrix(&weights.stacked(index, &[Proj::Down])?);
		passes.push(norm(packed.dense(&attn)));
		passes.push(project(tmp, qkv, fused, hidden, hidden + 2 * kv, WRITE));
		passes.push(pass(Kernel::Rotate, u32::midpoint(hidden, kv).div_ceil(128), &[
			fused, cos, sin, hidden, kv, dim, 0, base, stride,
		]));
		passes.push(pass(Kernel::Attend, hidden / dim, &[
			fused, tmp, scores, hidden, kv, dim, 0, base, stride, positions,
		]));
		passes.push(project(tmp, out, 0, hidden, hidden, ADD));
		passes.push(norm(packed.dense(&mlp)));
		passes.push(project(tmp, gate_up, fused, hidden, 2 * inter, WRITE));
		passes.push(pass(Kernel::Activate, inter.div_ceil(128), &[fused, tmp, inter]));
		passes.push(project(tmp, down, 0, inter, hidden, ADD));
	}
	passes.push(norm(packed.dense(&weights.output_norm()?)));
	passes.push(project(tmp, embed, 0, hidden, vocab, LOGITS));
	passes.push(pass(Kernel::LogProbs, 1, &[vocab]));
	Ok(passes)
}

/// Only the token counts, KV position and starting residual row vary. Omit
/// the entire output head on chunks strictly before the requested suffix.
fn prepare(passes: &mut [Pass], pos: usize, n: usize, kept: usize) -> &[Pass] {
	let head_at = passes.len() - 3;
	let (body, head) = passes.split_at_mut(head_at);
	for step in body {
		step.groups[1] = n as u32;
		if matches!(step.kernel, Kernel::Rotate | Kernel::Attend) {
			step.params[6] = pos as u32;
		}
	}
	if kept == 0 {
		return &passes[..head_at];
	}
	let hidden = head[0].params[3];
	head[0].params[0] = (n - kept) as u32 * hidden;
	for step in head {
		step.groups[1] = kept as u32;
	}
	passes
}

/// A Vulkan decoder with a position-major KV cache.
pub(super) struct VulkanLlama {
	gpu:       Gpu,
	passes:    Vec<Pass>,
	vocab:     usize,
	positions: usize,
	len:       usize,
	stride:    usize,
}

impl VulkanLlama {
	/// Initialize Vulkan before reading tensors so CPU fallback packs no GPU
	/// weights.
	///
	/// # Errors
	/// Fails for unsupported shapes, unreadable tensors or Vulkan setup errors.
	pub(super) fn load(weights: &mut LlamaWeights<impl Read + Seek>) -> anyhow::Result<Self> {
		let layout = Layout::new(weights.config())?;
		let mut gpu =
			Gpu::new(layout.weight_words, layout.scratch_words, layout.kv_words, layout.io_words)?;
		let mut packed = Packed(Vec::with_capacity(layout.weight_words));
		let passes = record(weights, &layout, &mut packed)?;
		gpu.upload_weights(&packed.0)?;
		Ok(Self {
			gpu,
			passes,
			vocab: weights.config().vocab_size,
			positions: weights.config().max_position_embeddings,
			len: 0,
			stride: layout.stride as usize,
		})
	}
}

impl Decoder for VulkanLlama {
	fn vocab_size(&self) -> usize {
		self.vocab
	}

	fn truncate(&mut self, len: usize) {
		if len < self.len {
			self.len = len;
			self.gpu.truncate(len * self.stride);
		}
	}

	fn last_kv(&self) -> anyhow::Result<KvRow> {
		ensure!(self.len > 0, "no KV snapshot since the last cut");
		Ok(KvRow::Host(self.gpu.last_kv()?))
	}

	fn restore(&mut self, at: usize, row: &KvRow) -> anyhow::Result<()> {
		let len = std::mem::take(&mut self.len);
		let KvRow::Host(row) = row;
		ensure!(at <= len && at < self.positions, "invalid KV restore position {at}");
		ensure!(row.len() == self.stride, "KV row of another model");
		self.gpu.restore(at * self.stride, row)?;
		self.len = at + 1;
		Ok(())
	}

	fn forward_root(&mut self, tokens: &[u32], keep_from: usize) -> anyhow::Result<Vec<f32>> {
		self.forward_inner(tokens, keep_from, false)
	}

	fn forward(&mut self, tokens: &[u32], keep_from: usize) -> anyhow::Result<Vec<f32>> {
		self.forward_inner(tokens, keep_from, true)
	}
}

impl VulkanLlama {
	fn forward_inner(
		&mut self,
		tokens: &[u32],
		keep_from: usize,
		snapshot_last: bool,
	) -> anyhow::Result<Vec<f32>> {
		// Commit the new length and snapshot only after the final submission.
		let mut pos = std::mem::take(&mut self.len);
		// A failed restore or forward leaves len zero. Never submit its staged
		// suffix as part of the next, unrelated sequence.
		self.gpu.truncate(pos * self.stride);
		ensure!(keep_from < tokens.len(), "nothing to score");
		ensure!(
			tokens.len() <= self.positions - pos,
			"sequence exceeds {} positions",
			self.positions
		);
		for &token in tokens {
			ensure!((token as usize) < self.vocab, "token {token} out of range");
		}
		let count = (tokens.len() - keep_from)
			.checked_mul(self.vocab)
			.filter(|&words| words <= isize::MAX as usize / size_of::<f32>())
			.context("Vulkan decoder output too large")?;
		let mut output = vec![0.0; count];
		let mut remaining = output.as_mut_slice();
		let keep = pos + keep_from;
		let end = pos + tokens.len();
		let stride = self.stride;
		for ids in tokens.chunks(CHUNK) {
			let next = pos + ids.len();
			let kept = next.saturating_sub(keep.max(pos));
			let passes = prepare(&mut self.passes, pos, ids.len(), kept);
			let (rows, rest) = remaining.split_at_mut(kept * self.vocab);
			let snapshot = if snapshot_last && next == end {
				(next - 1) * stride..next * stride
			} else {
				0..0
			};
			self.gpu.run(ids, passes, rows, snapshot)?;
			remaining = rest;
			pos = next;
		}
		self.len = end;
		Ok(output)
	}
}

#[cfg(test)]
mod tests {
	use super::{
		super::config::tests::{random_weights, tiny_config},
		*,
	};

	#[test]
	fn staged_snapshots_survive_cuts_and_root_forwards_publish_no_snapshot() {
		// With 12 logits and a 256-word KV stride, two restores fit alongside
		// ids. The third forces a transfer before the next dispatch.
		let mut weights = random_weights(&tiny_config(12), 5);
		let mut gpu = match VulkanLlama::load(&mut weights) {
			Ok(model) => model,
			Err(error)
				if error.is::<Unavailable>()
					&& std::env::var("PI_SMOLLM_DEVICE").as_deref() != Ok("vulkan") =>
			{
				return;
			},
			Err(error) => panic!("Vulkan setup failed: {error:#}"),
		};
		let mut saved = Vec::new();
		for token in 1..=3 {
			gpu.forward(&[token], 0).expect("score");
			saved.push(gpu.last_kv().expect("snapshot"));
		}
		let expected = gpu.forward(&[4], 0).expect("uninterrupted");
		gpu.truncate(0);
		gpu.forward_root(&[9, 10, 11], 2)
			.expect("overwrite device cache");
		gpu.restore(0, &saved[0]).expect("first");
		gpu.restore(1, &saved[2]).expect("temporary sibling");
		gpu.truncate(1);
		assert!(gpu.last_kv().is_err());
		gpu.restore(1, &saved[1]).expect("replace sibling");
		let staged = gpu.last_kv().expect("snapshot before submission");
		gpu.restore(2, &saved[2]).expect("flush full run");
		let replay = gpu.forward_root(&[4], 0).expect("replay");
		assert_eq!(replay, expected);
		assert!(gpu.last_kv().is_err());
		gpu.truncate(1);
		gpu.forward_root(&[9, 10], 1).expect("overwrite sibling");
		gpu.restore(1, &staged).expect("replay staged snapshot");
		gpu.restore(2, &saved[2]).expect("third");
		assert_eq!(gpu.forward(&[4], 0).expect("branch"), expected);
	}
}
