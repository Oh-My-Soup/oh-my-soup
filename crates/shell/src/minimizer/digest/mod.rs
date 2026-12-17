//! Group captured output without changing the captured bytes. Group IDs refer
//! to the first appearance of a key in one source, never to display order.

use std::{borrow::Cow, collections::HashMap};

use super::{detect, plan};

mod records;
mod render;
mod stats;
#[cfg(test)]
mod tests;

/// Limits apply independently to current and baseline input.
pub const MAX_INPUT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_LINES: usize = 200_000;

#[derive(Debug)]
pub struct Options<'a> {
	pub mode:    &'a str,
	/// The older source. Supplying it in auto mode selects delta mode.
	pub compare: Option<&'a str>,
	pub budget:  u32,
	/// One-based ID in the source being expanded.
	pub group:   Option<u32>,
	/// Zero-based occurrence within `group`.
	pub offset:  u32,
	/// Only for deciding whether to automatically present a Bash capture.
	pub command: Option<&'a str>,
}

#[derive(Debug, Default)]
pub struct Report {
	pub text:     String,
	pub groups:   u32,
	/// Unshown groups, or remaining occurrences on an expansion page.
	pub omitted:  u32,
	/// Explicit digests never authorize automatic presentation.
	pub eligible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kind {
	Error,
	Warning,
	Test,
	Progress,
	Log,
	Other,
}

pub(super) struct Record<'a> {
	pub kind: Kind,
	pub raw:  &'a str,
	pub key:  Cow<'a, str>,
	pub line: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
	Auto,
	Errors,
	Patterns,
	Delta,
	Stats,
	Expand,
}

impl Options<'_> {
	fn validate(&self) -> Result<Mode, String> {
		let mode = match self.mode {
			"auto" if self.compare.is_some() => Mode::Delta,
			"auto" => Mode::Auto,
			"errors" => Mode::Errors,
			"patterns" => Mode::Patterns,
			"delta" => Mode::Delta,
			"stats" => Mode::Stats,
			"expand" => Mode::Expand,
			_ => return Err("Unknown digest mode".into()),
		};
		if !(64..=16_000).contains(&self.budget) {
			return Err("Digest budget must be 64..16000".into());
		}
		if (mode == Mode::Delta) != self.compare.is_some() {
			return Err("Delta requires compare; compare is only valid in auto or delta".into());
		}
		if mode == Mode::Expand {
			if self.group.is_none_or(|id| id == 0) {
				return Err("Expand requires a positive group ID".into());
			}
		} else if self.group.is_some() || self.offset != 0 {
			return Err("Group and offset require expand mode".into());
		}
		if self.command.is_some() && !matches!(mode, Mode::Auto | Mode::Delta) {
			return Err("Automatic command presentation requires auto or delta mode".into());
		}
		Ok(mode)
	}
}

fn validate_source(text: &str) -> Result<(), String> {
	if text.len() > MAX_INPUT_BYTES {
		return Err("Digest source exceeds 8 MiB".into());
	}
	// Count separators with a following byte; CRLF counts once and a
	// terminating newline does not introduce an extra empty line.
	let breaks = text
		.as_bytes()
		.windows(2)
		.filter(|pair| pair[0] == b'\n' || (pair[0] == b'\r' && pair[1] != b'\n'));
	if breaks.count() >= MAX_LINES {
		return Err("Digest source exceeds 200000 lines".into());
	}
	Ok(())
}

#[derive(Clone, Copy)]
struct Sample<'a> {
	raw:  &'a str,
	line: usize,
}

struct Group<'a> {
	id:       u32,
	count:    u32,
	baseline: u32,
	sample:   Sample<'a>,
}

type Groups<'a> = HashMap<(Kind, Cow<'a, str>), Group<'a>>;

#[derive(Default)]
struct Index<'a> {
	groups:      Groups<'a>,
	occurrences: Vec<Sample<'a>>,
}

impl<'a> Index<'a> {
	/// Index current first. An overlapping baseline group retains the current
	/// ID, but still advances the baseline's independent first-seen sequence.
	fn ingest(
		&mut self,
		text: &'a str,
		baseline: bool,
		expand: Option<u32>,
		cancelled: &impl Fn() -> bool,
	) -> Result<(usize, usize), String> {
		let mut unique = 0;
		let mut recognized = 0;
		let mut total = 0;
		records::records(text, cancelled, |record| {
			total += 1;
			recognized += usize::from(record.kind != Kind::Other);
			let sample = Sample { raw: record.raw, line: record.line };
			let group = self
				.groups
				.entry((record.kind, record.key))
				.or_insert(Group { id: unique + 1, count: 0, baseline: 0, sample });
			let count = if baseline {
				&mut group.baseline
			} else {
				&mut group.count
			};
			unique += u32::from(*count == 0);
			*count += 1;
			if expand == Some(group.id) {
				self.occurrences.push(sample);
			}
		})?;
		Ok((recognized, total))
	}
}

/// This is a presentation guard, not command dispatch. Unknown executables
/// must produce predominantly recognizable logs. A build may also contain a
/// large amount of unclassified tool chatter between its diagnostics.
fn automatic_command(command: &str) -> Option<bool> {
	if command.len() > 16 * 1024
		|| command.contains(['$', '`', '<', '>', '\n', '\r'])
		|| !matches!(plan::analyze(command), plan::CommandPlan::Single { .. })
	{
		return None;
	}
	let identity = detect::detect(command)?;
	let program = identity
		.program
		.strip_suffix(".exe")
		.unwrap_or(&identity.program);
	if matches!(
		program,
		"." | "source"
			| "trap"
			| "eval"
			| "exec"
			| "sh"
			| "bash"
			| "zsh"
			| "fish"
			| "cmd"
			| "pwsh"
			| "powershell"
			| "echo"
			| "printf"
			| "cat"
			| "bat"
			| "head"
			| "tail"
			| "less"
			| "more"
			| "read"
			| "sed"
			| "awk"
			| "cut"
			| "sort"
			| "uniq"
			| "tr"
			| "strings"
			| "tee"
			| "grep"
			| "egrep"
			| "fgrep"
			| "rg"
			| "find"
			| "fd"
			| "ls"
			| "tree"
			| "diff"
			| "git"
			| "hg"
			| "svn"
			| "jq"
			| "yq"
			| "json"
			| "curl"
			| "wget"
			| "printenv"
			| "env"
			| "set"
			| "declare"
			| "export"
			| "type"
			| "history"
			| "nl"
	) || command.split_ascii_whitespace().any(|arg| {
		let name = arg
			.trim_matches(['\'', '"'])
			.split('=')
			.next()
			.unwrap_or_default();
		matches!(
			name,
			"--json"
				| "-json"
				| "--ndjson"
				| "--jsonl"
				| "--outputjson"
				| "--xml"
				| "--csv"
				| "--yaml"
				| "--porcelain"
				| "--machine"
				| "--parseable"
				| "--format"
				| "--reporter"
				| "--output-format"
				| "--message-format"
				| "--error-format"
				| "--test-reporter"
				| "--raw"
				| "--null"
				| "-0"
				| "json"
				| "xml"
				| "junit"
				| "sarif"
				| "csv"
				| "yaml"
		)
	}) {
		return None;
	}
	Some(match program {
		"cargo" | "go" | "dotnet" | "bun" | "npm" | "pnpm" | "yarn" => matches!(
			identity.subcommand.as_deref(),
			Some(
				"build" | "test" | "check" | "clippy" | "lint" | "nextest" | "bench" | "dev" | "start"
			)
		),
		"rustc" | "gcc" | "g++" | "clang" | "clang++" | "cl" | "tsc" | "eslint" | "javac" | "mvn"
		| "mvnw" | "gradle" | "gradlew" | "make" | "cmake" | "ninja" | "ctest" | "pytest"
		| "jest" | "vitest" | "playwright" | "journalctl" => true,
		"docker" | "kubectl" => identity.subcommand.as_deref() == Some("logs"),
		_ => false,
	})
}

fn structured(text: &str) -> bool {
	text.contains('\0')
		|| text.lines().any(|line| {
			let line = line.trim_start_matches('\u{feff}').trim_start();
			line.starts_with('{')
				|| line.starts_with("<?xml")
				|| line.starts_with("--- ")
				|| line.strip_prefix('[').is_some_and(|tail| {
					let tail = tail.trim_start();
					tail.is_empty() || tail.starts_with(['{', '"', '[', ']'])
				})
		})
}

fn check_cancelled(cancelled: &impl Fn() -> bool) -> Result<(), String> {
	if cancelled() {
		return Err("Digest cancelled".into());
	}
	Ok(())
}

/// Summarize a source using the caller's tokenizer for the complete response.
pub fn digest(
	input: &str,
	options: &Options<'_>,
	count: impl Fn(&str) -> u32,
) -> Result<Report, String> {
	digest_with_cancel(input, options, count, || false)
}

/// Cancellable variant for native background tasks.
pub fn digest_with_cancel(
	input: &str,
	options: &Options<'_>,
	count: impl Fn(&str) -> u32,
	cancelled: impl Fn() -> bool,
) -> Result<Report, String> {
	check_cancelled(&cancelled)?;
	let mode = options.validate()?;
	validate_source(input)?;
	if let Some(baseline) = options.compare {
		validate_source(baseline)?;
	}
	let known = if let Some(command) = options.command {
		let Some(build) = automatic_command(command) else {
			return Ok(Report::default());
		};
		if structured(input) || options.compare.is_some_and(structured) {
			return Ok(Report::default());
		}
		build
	} else {
		false
	};
	let mut index = Index::default();
	let (recognized, total) = index.ingest(input, false, options.group, &cancelled)?;
	if options.command.is_some() && (recognized < 3 || (!known && recognized * 2 < total)) {
		return Ok(Report::default());
	}
	if let Some(baseline) = options.compare {
		index.ingest(baseline, true, None, &cancelled)?;
	}
	check_cancelled(&cancelled)?;
	let (text, omitted) = if let Some(id) = options.group {
		render::expand(&index.occurrences, id, options.offset, options.budget, &count)?
	} else {
		let stats = if matches!(mode, Mode::Auto | Mode::Stats) {
			stats::summarize(input)
		} else {
			None
		};
		check_cancelled(&cancelled)?;
		render::summary(&index.groups, mode, stats.as_deref(), options.budget, &count)?
	};
	check_cancelled(&cancelled)?;
	Ok(Report {
		text,
		groups: index.groups.len() as u32,
		omitted,
		eligible: options.command.is_some(),
	})
}
