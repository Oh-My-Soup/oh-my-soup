//! Bound candidate bytes independently of token cost. Count a whole page,
//! including its notices, then bisect row boundaries only if it overflows.

use std::{cmp::Reverse, collections::HashSet, fmt::Write as _};

use super::{Group, Groups, Kind, Mode, Sample, records};

impl Kind {
	const fn label(self) -> &'static str {
		match self {
			Self::Error => "error",
			Self::Warning => "warning",
			Self::Test => "test",
			Self::Progress => "progress",
			Self::Log => "log",
			Self::Other => "other",
		}
	}

	const fn rank(self) -> u8 {
		match self {
			Self::Error => 0,
			Self::Warning => 1,
			Self::Test => 2,
			Self::Log => 3,
			Self::Progress => 4,
			Self::Other => 5,
		}
	}
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Change {
	New,
	Changed,
	Resolved,
	Unchanged,
}

impl Group<'_> {
	const fn change(&self) -> Change {
		match (self.baseline, self.count) {
			(0, _) => Change::New,
			(_, 0) => Change::Resolved,
			(old, new) if old == new => Change::Unchanged,
			_ => Change::Changed,
		}
	}

	fn prefix(&self, text: &mut String, kind: Kind, delta: bool) {
		let Self { id, count, baseline, sample } = *self;
		let label = kind.label();
		let line = sample.line;
		if delta {
			let change = match self.change() {
				Change::New => "new",
				Change::Changed => "changed",
				Change::Resolved => "resolved baseline",
				Change::Unchanged => "unchanged",
			};
			let diff = i64::from(count) - i64::from(baseline);
			let _ = write!(text, "{change} #{id} {label} {baseline} -> {count} ({diff:+}) L{line}: ");
		} else {
			let _ = write!(text, "#{id} {label} ×{count} L{line}: ");
		}
	}
}

/// Retain both the diagnostic prefix and the tail (often a path or cause).
fn clipped(text: &mut String, value: &str, keep: usize) {
	if value.len() <= keep {
		text.push_str(value);
		return;
	}
	let tail = keep / 3;
	let left = value.floor_char_boundary(keep - tail);
	let right = value.ceil_char_boundary(value.len() - tail);
	text.push_str(&value[..left]);
	let _ = write!(text, "…[+{} bytes]…", right - left);
	text.push_str(&value[right..]);
}

fn sample<'a>(text: &mut String, raw: &'a str, limit: usize, frames: &mut HashSet<&'a str>) {
	let start = text.len();
	let mut shared = 0;
	let mut rest = raw;
	for line in raw.split_inclusive('\n') {
		let remaining = limit.saturating_sub(text.len() - start);
		if line.len() > remaining {
			clipped(text, rest, remaining);
			break;
		}
		let frame = line.trim();
		if rest.len() != raw.len() && records::is_frame(frame) && !frames.insert(frame) {
			shared += 1;
		} else {
			text.push_str(line);
		}
		rest = &rest[line.len()..];
	}
	if shared != 0 {
		let _ = write!(text, " [{shared} shared frames omitted]");
	}
}

#[derive(Clone, Copy, Default)]
struct End {
	bytes:   usize,
	omitted: u32,
	errors:  u32,
	stats:   u32,
}

impl End {
	fn notice(self, text: &mut String, occurrences: Option<u32>) {
		let Self { omitted, errors, stats, .. } = self;
		if omitted != 0 {
			if let Some(total) = occurrences {
				let _ = write!(text, "{omitted} remaining; next offset={}", total - omitted);
				return;
			}
			let _ = write!(text, "omitted: {omitted} groups");
			if errors != 0 {
				let _ = write!(text, " ({errors} unique errors)");
			}
		}
		if stats != 0 {
			if omitted != 0 {
				text.push_str("; ");
			}
			let _ = write!(text, "{stats} stats lines omitted");
		}
		if text.ends_with('\n') {
			text.pop();
		}
	}
}

struct Page {
	text:        String,
	ends:        Vec<End>,
	remaining:   End,
	occurrences: Option<u32>,
	max_bytes:   usize,
}

impl Page {
	const fn new(budget: u32, remaining: End, occurrences: Option<u32>) -> Self {
		Self {
			text: String::new(),
			ends: Vec::new(),
			remaining,
			occurrences,
			max_bytes: budget as usize * 8,
		}
	}

	fn mark(&mut self) {
		self.remaining.bytes = self.text.len();
		self.ends.push(self.remaining);
	}

	fn add_stats(&mut self, stats: Option<&str>) {
		if let Some(stats) = stats {
			for line in stats.lines() {
				if self.text.len() >= self.max_bytes {
					break;
				}
				clipped(&mut self.text, line, self.max_bytes);
				self.text.push('\n');
				self.remaining.stats -= 1;
				self.mark();
			}
		}
	}

	fn finish(
		mut self,
		budget: u32,
		count: &impl Fn(&str) -> u32,
		first_sample: Option<(usize, &str)>,
	) -> Result<(String, u32), String> {
		self.remaining.notice(&mut self.text, self.occurrences);
		if count(&self.text) <= budget {
			return Ok((self.text, self.remaining.omitted));
		}
		// The full-page notice can be shorter than any partial-page notice.
		// Probe it first (above), then search the earlier row boundaries.
		let mut trial = String::new();
		let mut low = 0;
		let mut high = self.ends.len() - 1;
		while high - low > 1 {
			let mid = usize::midpoint(low, high);
			let end = self.ends[mid];
			trial.clear();
			trial.push_str(&self.text[..end.bytes]);
			end.notice(&mut trial, self.occurrences);
			if count(&trial) <= budget {
				low = mid;
			} else {
				high = mid;
			}
		}
		if low == 0
			&& let Some(first) = self.ends.get(1)
		{
			// Do not skip an oversized first occurrence or return its own
			// offset as the next page. Explicitly label any missing bytes.
			let (header, row) = if let Some(first) = first_sample {
				// Keep the group ID and source line intact. Clip against the
				// original, not the byte-capped candidate, for an exact tally.
				first
			} else {
				let header = self.ends[0].bytes;
				(header, &self.text[header..first.bytes - 1])
			};
			let mut keep = row.len().min(self.max_bytes) / 2;
			while keep >= 8 {
				trial.clear();
				trial.push_str(&self.text[..header]);
				clipped(&mut trial, row, keep);
				trial.push('\n');
				first.notice(&mut trial, self.occurrences);
				if count(&trial) <= budget {
					return Ok((trial, first.omitted));
				}
				keep /= 2;
			}
		}
		let end = self.ends[low];
		self.text.truncate(end.bytes);
		end.notice(&mut self.text, self.occurrences);
		if low == 0 && (self.occurrences.is_some() || count(&self.text) > budget) {
			return Err("Digest budget too small for the page and omission notice".into());
		}
		Ok((self.text, end.omitted))
	}
}

pub(super) fn expand(
	samples: &[Sample<'_>],
	id: u32,
	offset: u32,
	budget: u32,
	count: &impl Fn(&str) -> u32,
) -> Result<(String, u32), String> {
	if samples.is_empty() {
		return Err("Unknown digest group ID".into());
	}
	let total = samples.len() as u32;
	if offset >= total {
		return Err(format!("Offset must be less than the group count ({total})"));
	}
	let remaining = End { omitted: total - offset, ..End::default() };
	let mut page = Page::new(budget, remaining, Some(total));
	page.mark();
	let mut first = None;
	for sample in &samples[offset as usize..] {
		if page.text.len() >= page.max_bytes {
			break;
		}
		let _ = write!(page.text, "#{id} L{}: ", sample.line);
		first.get_or_insert((page.text.len(), sample.raw));
		clipped(&mut page.text, sample.raw, page.max_bytes);
		page.text.push('\n');
		page.remaining.omitted -= 1;
		page.mark();
	}
	page.finish(budget, count, first)
}

pub(super) fn summary(
	groups: &Groups<'_>,
	mode: Mode,
	stats: Option<&str>,
	budget: u32,
	count: &impl Fn(&str) -> u32,
) -> Result<(String, u32), String> {
	let delta = mode == Mode::Delta;
	let stats = stats.or_else(|| (mode == Mode::Stats).then_some("No numeric or JSON statistics"));
	let mut remaining = End {
		omitted: groups.len() as u32,
		stats: stats.map_or(0, |text| text.lines().count() as u32),
		..End::default()
	};
	let mut changes = [0_u32; 4];
	let mut rows = Vec::new();
	for ((kind, key), group) in groups {
		remaining.errors += u32::from(*kind == Kind::Error);
		if delta {
			changes[group.change() as usize] += 1;
		}
		if matches!(mode, Mode::Errors | Mode::Stats) && !matches!(kind, Kind::Error | Kind::Warning)
		{
			continue;
		}
		rows.push((*kind, key.as_ref(), group));
	}
	let mut page = Page::new(budget, remaining, None);
	if delta {
		let [new, changed, resolved, unchanged] = changes;
		let _ = writeln!(
			page.text,
			"baseline -> current: {new} new, {changed} changed, {resolved} resolved, {unchanged} \
			 unchanged"
		);
		if count(&page.text) > budget / 2 {
			page.text.truncate("baseline -> current".len());
			page.text.push('\n');
		}
	} else if rows.is_empty() && stats.is_none() {
		page.text.push_str(if mode == Mode::Errors {
			"No recognized diagnostics\n"
		} else {
			"No records\n"
		});
	}
	page.mark();
	// Every group prefix is longer than ten bytes. Avoid sorting the tail
	// of a large artifact that cannot possibly fit on this page.
	let limit = page.max_bytes / 10 + 1;
	let rank = |&(kind, _, group): &(Kind, &str, &Group<'_>)| {
		(kind.rank(), group.change(), Reverse(group.count.max(group.baseline)), group.id)
	};
	if rows.len() > limit {
		rows.select_nth_unstable_by_key(limit, rank);
		rows.truncate(limit);
	}
	rows.sort_unstable_by_key(rank);
	let mut frames = HashSet::new();
	let keep = (budget as usize * 2 / remaining.errors.clamp(1, 8) as usize).clamp(96, 2048);
	let mut stats = stats;
	for (kind, key, group) in rows {
		if !matches!(kind, Kind::Error | Kind::Warning) {
			page.add_stats(stats.take());
		}
		if page.text.len() >= page.max_bytes {
			break;
		}
		group.prefix(&mut page.text, kind, delta);
		let raw = group.sample.raw;
		if (mode == Mode::Patterns || group.count.max(group.baseline) > 1)
			&& !key.is_empty()
			&& key != raw
			&& !key.contains(['\n', '\r'])
		{
			clipped(&mut page.text, key, keep / 2);
			page.text.push_str("; sample: ");
		}
		sample(&mut page.text, raw, keep, &mut frames);
		page.text.push('\n');
		page.remaining.omitted -= 1;
		page.remaining.errors -= u32::from(kind == Kind::Error);
		page.mark();
	}
	page.add_stats(stats);
	page.finish(budget, count, None)
}
