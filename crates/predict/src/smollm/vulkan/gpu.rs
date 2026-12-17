//! Decoder passes and KV staging over the shared Vulkan compute queue.

use std::{ops::Range, slice};

use anyhow::{Result, ensure};
use oms_vulkan::{Compute, spirv};

use super::{CHUNK, Layout};

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Kernel {
	Embed,
	Norm,
	Project,
	Rotate,
	Attend,
	Activate,
	LogProbs,
}

pub(super) struct Pass {
	pub kernel: Kernel,
	pub groups: [u32; 3],
	pub params: [u32; 16],
}

const KV: usize = 2;
const IO: usize = 3;
const SPV: &[u8] = include_bytes!("decoder.spv");
static CODE: [u32; SPV.len() / 4] = spirv(SPV);

pub(super) struct Gpu {
	compute:  Compute,
	kv_words: usize,
	/// Contiguous KV destination in words, staged in IO after the token ids.
	restores: Range<usize>,
	/// Last valid snapshot in IO, from a restore or a completed download.
	snapshot: Range<usize>,
}

const fn floats(words: &[u32]) -> &[f32] {
	// SAFETY: f32 has u32's alignment and size and admits all bit patterns.
	unsafe { slice::from_raw_parts(words.as_ptr().cast(), words.len()) }
}

impl Gpu {
	pub(super) fn new(layout: &Layout) -> Result<Self> {
		let sizes = [layout.weight_words, layout.scratch_words, layout.kv_words, layout.io_words];
		let names = [c"embed", c"norm", c"project", c"rotate", c"attend", c"activate", c"logprobs"];
		// SAFETY: the bundled decoder.slang entry points use the four storage
		// bindings and 16 push words within Vulkan 1.1's guaranteed limits.
		let compute = unsafe { Compute::new(sizes, &CODE, &names)? };
		Ok(Self { compute, kv_words: layout.kv_words, restores: 0..0, snapshot: 0..0 })
	}

	pub(super) fn upload_weights(&mut self, weights: &[u32]) -> Result<()> {
		self.truncate(0);
		self.compute.upload_input(weights)
	}

	fn record_restores(&mut self) -> Result<()> {
		let range = std::mem::take(&mut self.restores);
		if !range.is_empty() {
			// SAFETY: restore stages each row contiguously after the token ids
			// before extending the range. Truncation can only shorten it.
			unsafe { self.compute.copy(IO, CHUNK, KV, range.start, range.len())? };
		}
		Ok(())
	}

	pub(super) fn truncate(&mut self, words: usize) {
		self.snapshot = 0..0;
		self.restores.end = self.restores.end.min(words).max(self.restores.start);
	}

	pub(super) fn restore(&mut self, offset: usize, row: &[f32]) -> Result<()> {
		let capacity = self.kv_words;
		ensure!(offset <= capacity && row.len() <= capacity - offset, "Vulkan upload out of bounds");
		let staging = self.compute.io().len().saturating_sub(CHUNK);
		ensure!(row.len() <= staging, "Vulkan upload exceeds staging buffer");
		self.truncate(offset);
		// A long replay can exceed the IO allocation. Flush only a full run;
		// the final run travels with the next compute dispatch.
		if !self.restores.is_empty()
			&& (self.restores.end != offset || self.restores.len() > staging - row.len())
		{
			self.compute.begin()?;
			self.record_restores()?;
			self.compute.submit()?;
		}
		if self.restores.is_empty() {
			self.restores = offset..offset;
		}
		let start = CHUNK + self.restores.len();
		let dst = &mut self.compute.io_mut()[start..start + row.len()];
		for (word, value) in dst.iter_mut().zip(row) {
			*word = value.to_bits();
		}
		self.restores.end += row.len();
		self.snapshot = start..start + row.len();
		Ok(())
	}

	pub(super) fn last_kv(&self) -> Result<Box<[f32]>> {
		ensure!(!self.snapshot.is_empty(), "no KV snapshot since the last cut");
		Ok(floats(&self.compute.io()[self.snapshot.clone()]).into())
	}

	pub(super) fn run(
		&mut self,
		ids: &[u32],
		passes: &[Pass],
		output: &mut [f32],
		snapshot: Range<usize>,
	) -> Result<()> {
		let io_words = self.compute.io().len();
		ensure!(
			ids.len() <= CHUNK
				&& ids.len() <= io_words
				&& output.len() <= io_words
				&& snapshot.len() <= io_words - output.len(),
			"Vulkan IO out of bounds"
		);
		ensure!(
			snapshot.is_empty() || snapshot.end <= self.kv_words,
			"Vulkan KV snapshot out of bounds"
		);
		ensure!(!passes.is_empty(), "empty Vulkan dispatch");
		self.snapshot = 0..0;
		self.compute.begin()?;
		self.compute.io_mut()[..ids.len()].copy_from_slice(ids);
		// Transfer reads staged IO before the first compute barrier permits
		// shaders to read restored KV and reuse IO for normalized scores.
		self.record_restores()?;
		for pass in passes {
			// SAFETY: record and prepare use the checked model layout, position
			// range and token ids. Each pass reads only prior writes or uploads.
			unsafe {
				self
					.compute
					.dispatch(pass.kernel as usize, pass.groups, &pass.params)?;
			};
		}
		if !snapshot.is_empty() {
			// SAFETY: forward_inner snapshots the last token's row. Each layer's
			// rotate pass writes its full key and value slice of that row before
			// this transfer. The barrier also orders embed's reads of the ids.
			unsafe {
				self
					.compute
					.copy(KV, snapshot.start, IO, output.len(), snapshot.len())?;
			};
		}
		self.compute.submit()?;
		self.snapshot = output.len()..output.len() + snapshot.len();
		output.copy_from_slice(floats(&self.compute.io()[..output.len()]));
		Ok(())
	}
}
