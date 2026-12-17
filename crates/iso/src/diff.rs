//! Backend-agnostic change capture.
//!
//! Two code paths, both producing a [`Diff`] = list of [`FileChange`]:
//!
//! - **Git mode.** When `merged/.git` exists we shell `git diff --no-color
//!   HEAD` plus `git ls-files --others --exclude-standard` (for untracked),
//!   split the output on `diff --git` headers, and emit one [`FileChange`] per
//!   file. Binary entries surface as `diff: None`.
//! - **Plain mode.** No `.git`; we merge two sorted tree walks, short-circuit
//!   on `(size, mtime-truncated-to-seconds)` equality, and batch modified text
//!   pairs for `oms-diff` in walk order. NUL within the first 8 KiB classifies
//!   the file as binary → `diff: None`.
//!
//! Per the PAL contract: for binary files we don't materialize the bytes
//! in the patch — callers that want them read directly from `merged`
//! (for `Added`/`Modified`) or `lower` (for `Removed`).

use std::{
	path::{Path, PathBuf},
	time::SystemTime,
};

use oms_diff::{
	HunkLine, LinePair, Run, diff_text_tokens, line_tokens_str, structured_patch_hunk_rows,
};
use tokio::process::Command;

use crate::{IsoError, IsoResult, command_failed};

/// Captured changes between a `lower` baseline and a `merged` view.
#[derive(Debug, Clone, Default)]
pub struct Diff {
	pub files: Vec<FileChange>,
}

impl Diff {
	pub const fn is_empty(&self) -> bool {
		self.files.is_empty()
	}

	/// Concatenated unified-diff text for every text-representable entry.
	/// Binary entries are skipped — enumerate via [`files`](Self::files)
	/// and copy them out-of-band if you need their contents.
	pub fn unified_text(&self) -> String {
		let mut out = String::new();
		for file in &self.files {
			let Some(diff) = &file.diff else { continue };
			if diff.is_empty() {
				continue;
			}
			if !out.is_empty() && !out.ends_with('\n') {
				out.push('\n');
			}
			out.push_str(diff);
		}
		out
	}
}

/// One entry in a [`Diff`].
///
/// `path` is relative to `merged`. `diff = None` means the file is binary
/// or otherwise text-unrepresentable — copy the contents from the merged
/// tree if you need them (or skip if you only care about text).
#[derive(Debug, Clone)]
pub struct FileChange {
	pub path: PathBuf,
	pub op:   ChangeKind,
	pub diff: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
	Added,
	Modified,
	Removed,
}

/// Default backend diff: git when available, mtime-skipped walk otherwise.
pub async fn default_diff(lower: &Path, merged: &Path) -> IsoResult<Diff> {
	if is_git_tree(merged).await {
		git_diff(merged).await
	} else {
		walk_diff(lower, merged).await
	}
}

async fn is_git_tree(merged: &Path) -> bool {
	tokio::fs::symlink_metadata(merged.join(".git"))
		.await
		.is_ok()
}

// ─── git mode ───────────────────────────────────────────────────────────────

async fn git_diff(merged: &Path) -> IsoResult<Diff> {
	// `--no-color`: keep ANSI out of patch text.
	// No `--binary`: we *want* git's `Binary files … differ` placeholder
	// so we can map it to `diff: None`.
	let tracked =
		git_run(merged, &["-c", "core.quotepath=off", "diff", "--no-color", "HEAD"]).await?;
	let mut files = Vec::new();
	parse_git_diff(&tracked, &mut files);
	drop(tracked);
	append_untracked(merged, &mut files).await?;
	files.sort_by(|a, b| a.path.cmp(&b.path));
	Ok(Diff { files })
}

async fn append_untracked(merged: &Path, files: &mut Vec<FileChange>) -> IsoResult<()> {
	let untracked_list = git_run(merged, &[
		"-c",
		"core.quotepath=off",
		"ls-files",
		"--others",
		"--exclude-standard",
		"-z",
	])
	.await?;

	let mut untracked_paths: Vec<&[u8]> = untracked_list
		.split(|b| *b == 0)
		.filter(|s| !s.is_empty())
		.collect();
	untracked_paths.sort_unstable();

	// Keep at most two no-index processes (and their stdout buffers) in
	// flight. Consume results in path order, including failures.
	let (pairs, tail) = untracked_paths.as_chunks::<2>();
	for &[first, second] in pairs {
		// Fail fast on the first path, but defer any second error until the
		// first succeeds so completion order never picks the reported error.
		let (a, b) = tokio::try_join!(
			biased;
			untracked_diff(merged, first),
			async { Ok(untracked_diff(merged, second).await) },
		)?;
		parse_git_diff(&a, files);
		drop(a);
		parse_git_diff(&b?, files);
	}
	if let &[last] = tail {
		parse_git_diff(&untracked_diff(merged, last).await?, files);
	}
	Ok(())
}

async fn untracked_diff(merged: &Path, path: &[u8]) -> IsoResult<Vec<u8>> {
	let path = std::str::from_utf8(path)
		.map_err(|err| IsoError::other(format!("untracked path is not valid UTF-8: {err}")))?;
	git_run_allow_exit1(merged, &[
		"-c",
		"core.quotepath=off",
		"diff",
		"--no-color",
		"--no-index",
		git_null_path(),
		path,
	])
	.await
}

#[cfg(windows)]
const fn git_null_path() -> &'static str {
	"NUL"
}

#[cfg(not(windows))]
const fn git_null_path() -> &'static str {
	"/dev/null"
}

/// Format a failed `git` invocation, rendering a signal death as `exit ?`.
fn git_failure(args: &[&str], output: &std::process::Output) -> IsoError {
	command_failed(
		format_args!("git {}", args.join(" ")),
		output
			.status
			.code()
			.map_or_else(|| "?".into(), |c| c.to_string()),
		&output.stderr,
	)
}

async fn git_run(cwd: &Path, args: &[&str]) -> IsoResult<Vec<u8>> {
	let output = git_spawn(cwd, args).await?;
	if !output.status.success() {
		return Err(git_failure(args, &output));
	}
	Ok(output.stdout)
}

/// `git diff --no-index` returns exit code 1 when files differ — that's
/// not an error for us, treat it as success with the produced patch.
async fn git_run_allow_exit1(cwd: &Path, args: &[&str]) -> IsoResult<Vec<u8>> {
	let output = git_spawn(cwd, args).await?;
	if output.status.success() || output.status.code() == Some(1) {
		return Ok(output.stdout);
	}
	Err(git_failure(args, &output))
}

async fn git_spawn(cwd: &Path, args: &[&str]) -> IsoResult<std::process::Output> {
	let mut cmd = Command::new("git");
	cmd.arg("-C").arg(cwd).args(args);
	cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
	cmd.output().await.map_err(|err| {
		if err.kind() == std::io::ErrorKind::NotFound {
			IsoError::unavailable("`git` not on PATH; cannot capture diff for git-tracked tree")
		} else {
			IsoError::other(format!("spawn git: {err}"))
		}
	})
}

/// Split a `git diff` blob into per-file [`FileChange`] entries. Each
/// entry covers exactly one `diff --git a/<path> b/<path>` block. Binary
/// blocks are emitted with `diff: None`; the rest carry their original
/// unified-diff slice unchanged so `git apply` produces byte-identical
/// results downstream.
fn parse_git_diff(blob: &[u8], out: &mut Vec<FileChange>) {
	let Ok(text) = std::str::from_utf8(blob) else {
		return;
	};
	let mut lines = text.split_inclusive('\n').peekable();
	let mut offset = 0;
	while let Some(header) = lines.next() {
		let start = offset;
		offset += header.len();
		let Some(rest) = header.strip_prefix("diff --git ") else {
			continue;
		};
		let Some((_, b)) = rest.trim_end_matches('\n').split_once(' ') else {
			continue;
		};
		let mut op = ChangeKind::Modified;
		let mut binary = false;
		while let Some(line) = lines.next_if(|line| !line.starts_with("diff --git ")) {
			offset += line.len();
			if line.starts_with("new file mode ") {
				op = ChangeKind::Added;
			} else if line.starts_with("deleted file mode ") {
				op = ChangeKind::Removed;
			} else if line.starts_with("Binary files ") || line.starts_with("GIT binary patch") {
				binary = true;
			}
		}
		out.push(FileChange {
			path: PathBuf::from(b.strip_prefix("b/").unwrap_or(b)),
			op,
			diff: (!binary).then(|| text[start..offset].to_owned()),
		});
	}
}

// ─── plain mode ─────────────────────────────────────────────────────────────

async fn walk_diff(lower: &Path, merged: &Path) -> IsoResult<Diff> {
	let lower = lower.to_path_buf();
	let merged = merged.to_path_buf();
	tokio::task::spawn_blocking(move || walk_diff_blocking(&lower, &merged))
		.await
		.map_err(|err| IsoError::other(format!("walk_diff join: {err}")))?
}

fn walk_diff_blocking(lower: &Path, merged: &Path) -> IsoResult<Diff> {
	let mut before = index_tree(lower)?.into_iter().peekable();
	let mut diff = PlainDiff::default();
	for new in index_tree(merged)? {
		while let Some(old) = before.next_if(|old| old.path < new.path) {
			diff.push(lower, merged, old.path, ChangeKind::Removed)?;
		}
		match before.next_if(|old| old.path == new.path) {
			None => diff.push(lower, merged, new.path, ChangeKind::Added)?,
			Some(old) if old.unchanged(&new) => {},
			Some(_) => diff.push(lower, merged, new.path, ChangeKind::Modified)?,
		}
	}
	for old in before {
		diff.push(lower, merged, old.path, ChangeKind::Removed)?;
	}
	diff.flush();
	Ok(Diff { files: diff.files })
}

struct TreeEntry {
	path:       PathBuf,
	len:        u64,
	mtime_secs: Option<u64>,
}

impl TreeEntry {
	fn unchanged(&self, other: &Self) -> bool {
		// Missing timestamps never establish equality, even if both are missing.
		self.len == other.len && self.mtime_secs.is_some() && self.mtime_secs == other.mtime_secs
	}
}

fn index_tree(root: &Path) -> IsoResult<Vec<TreeEntry>> {
	let mut out = Vec::new();
	if !root.exists() {
		return Ok(out);
	}
	walk(root, root, &mut out)?;
	out.sort_unstable_by(|a, b| a.path.cmp(&b.path));
	Ok(out)
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<TreeEntry>) -> IsoResult<()> {
	let entries = std::fs::read_dir(dir)
		.map_err(|err| IsoError::other(format!("read_dir {}: {err}", dir.display())))?;
	for entry in entries {
		let entry =
			entry.map_err(|err| IsoError::other(format!("dir entry in {}: {err}", dir.display())))?;
		let path = entry.path();
		let meta = entry
			.metadata()
			.map_err(|err| IsoError::other(format!("metadata {}: {err}", path.display())))?;
		if meta.is_dir() && !meta.is_symlink() {
			walk(root, &path, out)?;
			continue;
		}
		// Ignore subsecond precision lost across filesystems. As before, clamp
		// known pre-epoch times to zero, but keep unavailable mtimes distinct.
		let mtime_secs = meta.modified().ok().map(|time| {
			time
				.duration_since(SystemTime::UNIX_EPOCH)
				.map_or(0, |d| d.as_secs())
		});
		out.push(TreeEntry {
			path: path.strip_prefix(root).unwrap_or(&path).to_path_buf(),
			len: meta.len(),
			mtime_secs,
		});
	}
	Ok(())
}

const BATCH_PAIRS: usize = 256;
const BATCH_BYTES: usize = 8 * 1024 * 1024;

struct PendingText {
	index: usize,
	old:   String,
	new:   String,
}

#[derive(Default)]
struct PlainDiff {
	files:         Vec<FileChange>,
	pending:       Vec<PendingText>,
	pending_bytes: usize,
}

impl PlainDiff {
	fn push(&mut self, lower: &Path, merged: &Path, path: PathBuf, op: ChangeKind) -> IsoResult<()> {
		let (new_link, new_bytes) = if op == ChangeKind::Removed {
			(false, Vec::new())
		} else {
			read_entry(&merged.join(&path))?
		};
		let (old_link, old_bytes) = if op == ChangeKind::Added {
			(false, Vec::new())
		} else {
			read_entry(&lower.join(&path))?
		};
		// A metadata-only change has no hunks or mode lines, and its bare
		// `diff --git` header makes `git apply` misparse the next file's patch.
		if op == ChangeKind::Modified && old_link == new_link && old_bytes == new_bytes {
			return Ok(());
		}

		// Reserve the sorted output position even when immediate changes (e.g.
		// binaries and removals) are interleaved with deferred text patches.
		let index = self.files.len();
		self.files.push(FileChange { path, op, diff: None });
		let is_link = old_link || new_link;
		if !is_link && (looks_binary(&old_bytes) || looks_binary(&new_bytes)) {
			return Ok(());
		}
		let (Ok(old), Ok(new)) = (String::from_utf8(old_bytes), String::from_utf8(new_bytes)) else {
			return Ok(());
		};

		if !is_link && !old.is_empty() && !new.is_empty() {
			let bytes = old.capacity() + new.capacity();
			if bytes > BATCH_BYTES - self.pending_bytes {
				self.flush();
			}
			if bytes <= BATCH_BYTES {
				self.pending.push(PendingText { index, old, new });
				self.pending_bytes += bytes;
				if self.pending.len() == BATCH_PAIRS {
					self.flush();
				}
				return Ok(());
			}
		}
		render_single(&mut self.files[index], &old, &new, old_link, new_link);
		Ok(())
	}

	fn flush(&mut self) {
		match self.pending.as_slice() {
			[] => return,
			[text] => {
				render_single(&mut self.files[text.index], &text.old, &text.new, false, false);
			},
			pending => {
				let tokens: Vec<_> = pending
					.iter()
					.map(|text| (line_tokens_str(&text.old), line_tokens_str(&text.new)))
					.collect();
				let pairs: Vec<_> = tokens
					.iter()
					.map(|(old, new)| (old.as_slice(), new.as_slice()))
					.collect();
				let results = oms_diff::diff_batch::<str>(&pairs, oms_diff::BatchMode::Runs);
				for ((text, pair), result) in pending.iter().zip(pairs).zip(results) {
					let file = &mut self.files[text.index];
					let out = file.diff.insert(String::new());
					push_unified(out, &file.path.to_string_lossy(), file.op, false, pair, &result.runs);
				}
			},
		}
		self.pending.clear();
		self.pending_bytes = 0;
	}
}

/// Read one tree entry without following symlinks: regular files yield their
/// contents, symlinks yield the link target so an out-of-tree target's data
/// never lands in the patch (mirroring git's mode-120000 blob).
fn read_entry(path: &Path) -> IsoResult<(bool, Vec<u8>)> {
	if std::fs::symlink_metadata(path)
		.map_err(|err| IsoError::other(format!("metadata {}: {err}", path.display())))?
		.is_symlink()
	{
		let target = std::fs::read_link(path)
			.map_err(|err| IsoError::other(format!("readlink {}: {err}", path.display())))?;
		return Ok((true, target.to_string_lossy().into_owned().into_bytes()));
	}
	let bytes = std::fs::read(path)
		.map_err(|err| IsoError::other(format!("read {}: {err}", path.display())))?;
	Ok((false, bytes))
}

fn render_single(
	file: &mut FileChange,
	old: &str,
	new: &str,
	old_is_link: bool,
	new_is_link: bool,
) {
	let rel = file.path.to_string_lossy();
	let out = file.diff.insert(String::new());
	let mut push = |op, link, old: &str, new: &str| {
		let old = line_tokens_str(old);
		let new = line_tokens_str(new);
		let runs = diff_text_tokens(&old, &new);
		push_unified(out, &rel, op, link, (&old, &new), &runs);
	};
	if file.op == ChangeKind::Modified && old_is_link != new_is_link {
		// `git apply` rejects a single-block mode transition across filesystem
		// types, so use git's canonical delete + create representation.
		push(ChangeKind::Removed, old_is_link, old, "");
		push(ChangeKind::Added, new_is_link, "", new);
	} else {
		push(file.op, old_is_link || new_is_link, old, new);
	}
}

fn push_unified(
	out: &mut String,
	rel: &str,
	op: ChangeKind,
	is_link: bool,
	(old, new): LinePair<'_, str>,
	runs: &[Run],
) {
	use std::fmt::Write;

	// `git apply` requires the per-file header before any mode lines.
	let _ = writeln!(out, "diff --git a/{rel} b/{rel}");
	let mode = if is_link { 120000 } else { 100644 };
	match op {
		ChangeKind::Added => {
			let _ = writeln!(out, "new file mode {mode}");
		},
		ChangeKind::Removed => {
			let _ = writeln!(out, "deleted file mode {mode}");
		},
		ChangeKind::Modified => {},
	}
	let hunks = structured_patch_hunk_rows(Some(3), old, new, runs);
	if hunks.is_empty() {
		return;
	}
	let _ = match op {
		ChangeKind::Added => writeln!(out, "--- /dev/null\n+++ b/{rel}"),
		ChangeKind::Removed => writeln!(out, "--- a/{rel}\n+++ /dev/null"),
		ChangeKind::Modified => writeln!(out, "--- a/{rel}\n+++ b/{rel}"),
	};
	for hunk in hunks {
		let _ = write!(out, "@@ -");
		push_hunk_range(out, hunk.old_start, hunk.old_lines);
		out.push_str(" +");
		push_hunk_range(out, hunk.new_start, hunk.new_lines);
		out.push_str(" @@\n");
		for row in hunk.lines {
			let (sign, text) = match row {
				HunkLine::Context(text) => (' ', text),
				HunkLine::Removed(text) => ('-', text),
				HunkLine::Added(text) => ('+', text),
				HunkLine::NoNewlineAtEof => {
					out.push_str("\\ No newline at end of file\n");
					continue;
				},
			};
			out.push(sign);
			out.push_str(text);
			out.push('\n');
		}
	}
}

/// Unified ranges omit a count of one; empty sides name the preceding line.
fn push_hunk_range(out: &mut String, start: u32, count: u32) {
	use std::fmt::Write;

	match count {
		0 => {
			let _ = write!(out, "{},0", start - 1);
		},
		1 => {
			let _ = write!(out, "{start}");
		},
		_ => {
			let _ = write!(out, "{start},{count}");
		},
	}
}

fn looks_binary(bytes: &[u8]) -> bool {
	bytes.iter().take(8192).any(|&b| b == 0)
}

/// Apply-level regression tests: plain-mode symlink patches must survive the
/// real `git apply` with the correct filesystem type, not just the right
/// bytes. See PR #11443 review — a mode-120000 line without its
/// `diff --git` header produces a regular file instead of a symlink.
#[cfg(all(test, unix))]
mod tests {
	use std::{
		fs,
		io::Write as _,
		path::{Path, PathBuf},
		process::{Command, Stdio},
		sync::atomic::{AtomicU64, Ordering},
		time::{Duration, SystemTime, UNIX_EPOCH},
	};

	use super::*;

	struct TempDirGuard(PathBuf);

	impl TempDirGuard {
		fn new() -> Self {
			static COUNTER: AtomicU64 = AtomicU64::new(0);
			let nanos = SystemTime::now()
				.duration_since(UNIX_EPOCH)
				.expect("system time should be after epoch")
				.as_nanos();
			let dir = std::env::temp_dir().join(format!(
				"pi-iso-diff-test-{}-{nanos}-{}",
				std::process::id(),
				COUNTER.fetch_add(1, Ordering::Relaxed)
			));
			fs::create_dir_all(&dir).expect("create temp test directory");
			Self(dir)
		}

		fn path(&self) -> &Path {
			&self.0
		}
	}

	impl Drop for TempDirGuard {
		fn drop(&mut self) {
			let _ = fs::remove_dir_all(&self.0);
		}
	}

	/// One entry in a synthetic test tree: a regular file's contents or a
	/// symlink's target.
	enum Entry {
		File(&'static str),
		Link(&'static str),
	}

	fn write_tree(root: &Path, entries: &[(&str, Entry)], modified: SystemTime) {
		fs::create_dir_all(root).expect("create test tree root");
		for (name, entry) in entries {
			match entry {
				Entry::File(contents) => {
					let path = root.join(name);
					fs::write(&path, contents).expect("write test file");
					fs::set_times(&path, fs::FileTimes::new().set_modified(modified))
						.expect("set test file mtime");
				},
				Entry::Link(target) => {
					std::os::unix::fs::symlink(target, root.join(name)).expect("create test symlink");
				},
			}
		}
	}

	/// Render the plain-mode diff between two synthetic trees and pipe it
	/// through the real `git apply` against a fresh copy of `lower`. Returns
	/// the applied target tree and the emitted patch text.
	///
	/// Give regular files distinct mtimes across the trees so comparisons
	/// exercise the content check even when the files are the same size.
	fn apply_plain_diff(
		lower: &[(&str, Entry)],
		merged: &[(&str, Entry)],
	) -> (TempDirGuard, String) {
		let lower_dir = TempDirGuard::new();
		let merged_dir = TempDirGuard::new();
		let target_dir = TempDirGuard::new();
		let lower_time = UNIX_EPOCH + Duration::from_secs(60);
		let merged_time = UNIX_EPOCH + Duration::from_secs(120);
		write_tree(lower_dir.path(), lower, lower_time);
		write_tree(merged_dir.path(), merged, merged_time);
		// `git apply` starts from the lower state.
		write_tree(target_dir.path(), lower, lower_time);

		let diff = walk_diff_blocking(lower_dir.path(), merged_dir.path())
			.expect("plain walk should produce a diff");
		let patch: String = diff
			.files
			.iter()
			.filter_map(|change| change.diff.as_deref())
			.collect();
		assert!(!patch.is_empty(), "plain diff should render a text patch");

		let mut child = Command::new("git")
			.args(["apply", "--whitespace=nowarn"])
			.current_dir(target_dir.path())
			.stdin(Stdio::piped())
			.stdout(Stdio::piped())
			.stderr(Stdio::piped())
			.spawn()
			.expect("spawn git apply");
		child
			.stdin
			.as_mut()
			.expect("git apply stdin")
			.write_all(patch.as_bytes())
			.expect("write patch to git apply");
		let output = child.wait_with_output().expect("wait for git apply");
		assert!(
			output.status.success(),
			"git apply failed: {}{}",
			String::from_utf8_lossy(&output.stdout),
			String::from_utf8_lossy(&output.stderr)
		);

		(target_dir, patch)
	}

	/// The applied entry must match the merged tree's *type* — symlink vs
	/// regular file — plus its target or contents.
	fn assert_entry_matches(root: &Path, name: &str, entry: &Entry) {
		let path = root.join(name);
		match entry {
			Entry::File(contents) => {
				let meta = fs::symlink_metadata(&path)
					.unwrap_or_else(|err| panic!("{name} should exist: {err}"));
				assert!(!meta.is_symlink(), "{name} should be a regular file");
				assert_eq!(
					fs::read_to_string(&path).unwrap_or_else(|err| panic!("{name} readable: {err}")),
					*contents
				);
			},
			Entry::Link(target) => {
				let meta = fs::symlink_metadata(&path)
					.unwrap_or_else(|err| panic!("{name} should exist: {err}"));
				assert!(meta.is_symlink(), "{name} should be a symlink");
				assert_eq!(
					fs::read_link(&path)
						.expect("read link target")
						.to_string_lossy(),
					*target
				);
			},
		}
	}

	fn assert_absent(root: &Path, name: &str) {
		assert!(
			fs::symlink_metadata(root.join(name)).is_err(),
			"{name} should have been removed by the patch"
		);
	}

	#[test]
	fn unknown_mtimes_cannot_skip_a_change() {
		let entry = TreeEntry { path: PathBuf::new(), len: 4, mtime_secs: None };
		assert!(!entry.unchanged(&entry));
	}

	#[test]
	fn plain_merge_interleaves_removals_and_drains_the_tail() {
		let lower = TempDirGuard::new();
		let merged = TempDirGuard::new();
		write_tree(
			lower.path(),
			&[("z", Entry::File("last")), ("b", Entry::File("middle")), ("c", Entry::File("old"))],
			UNIX_EPOCH + Duration::from_secs(60),
		);
		write_tree(
			merged.path(),
			&[("c", Entry::File("changed")), ("a", Entry::File("first"))],
			UNIX_EPOCH + Duration::from_secs(120),
		);
		let diff = walk_diff_blocking(lower.path(), merged.path()).expect("merge trees");
		let changes: Vec<_> = diff
			.files
			.iter()
			.map(|f| (f.path.as_path(), f.op))
			.collect();
		assert_eq!(changes, [
			(Path::new("a"), ChangeKind::Added),
			(Path::new("b"), ChangeKind::Removed),
			(Path::new("c"), ChangeKind::Modified),
			(Path::new("z"), ChangeKind::Removed),
		]);
	}

	#[test]
	fn git_blocks_preserve_bytes_around_binary_changes() {
		let first = "diff --git a/a b/a\nnew file mode 100644\n+古\r\n+diff --git not a header\n";
		let binary =
			"diff --git a/b b/b\ndeleted file mode 100644\nBinary files a/b and /dev/null differ\n";
		let last = "diff --git a/c b/c\n+終";
		let mut files = Vec::new();
		parse_git_diff(format!("preamble\n{first}{binary}{last}").as_bytes(), &mut files);
		assert_eq!(files.len(), 3);
		assert_eq!(files[0].op, ChangeKind::Added);
		assert_eq!(files[0].diff.as_deref(), Some(first));
		assert_eq!(files[1].op, ChangeKind::Removed);
		assert!(files[1].diff.is_none());
		assert_eq!(files[2].op, ChangeKind::Modified);
		assert_eq!(files[2].diff.as_deref(), Some(last));
	}

	#[tokio::test]
	async fn untracked_pair_and_tail_keep_path_order() {
		let dir = TempDirGuard::new();
		git_run(dir.path(), &["init", "-q"])
			.await
			.expect("git init");
		write_tree(
			dir.path(),
			&[
				("c.txt", Entry::File("tail\n")),
				("b.txt", Entry::File("binary\0data")),
				("a.txt", Entry::File("first\n")),
			],
			SystemTime::now(),
		);
		let mut files = Vec::new();
		append_untracked(dir.path(), &mut files)
			.await
			.expect("capture untracked files");
		assert_eq!(files.len(), 3);
		assert!(files.iter().all(|file| file.op == ChangeKind::Added));
		assert_eq!(files[0].path, Path::new("a.txt"));
		assert!(files[0].diff.as_deref().unwrap().ends_with("+first\n"));
		assert_eq!(files[1].path, Path::new("b.txt"));
		assert!(files[1].diff.is_none());
		assert_eq!(files[2].path, Path::new("c.txt"));
		assert!(files[2].diff.as_deref().unwrap().ends_with("+tail\n"));
	}

	#[test]
	fn git_diff_parser_keeps_line_endings_and_final_unterminated_line() {
		let input = "diff --git a/text b/text\n--- a/text\n+++ b/text\n@@ -1 +1 @@\n-old\r\n+new";
		let mut changes = Vec::new();
		super::parse_git_diff(input.as_bytes(), &mut changes);
		assert_eq!(changes.len(), 1);
		assert_eq!(changes[0].diff.as_deref(), Some(input));
	}

	#[test]
	fn unicode_eof_and_separated_hunks_apply() {
		let before = "古\n1\n2\n3\n4\n5\n6\n7\nfin\n";
		let after = "新\n1\n2\n3\n4\n5\n6\n7\n終";
		let (target, patch) =
			apply_plain_diff(&[("text", Entry::File(before))], &[("text", Entry::File(after))]);
		assert_entry_matches(target.path(), "text", &Entry::File(after));
		assert_eq!(patch.matches("@@ -").count(), 2);
		assert!(patch.ends_with("+終\n\\ No newline at end of file\n"), "{patch}");
	}

	#[test]
	fn plain_batches_keep_patches_on_sorted_paths_across_binary_and_one_sided_changes() {
		let lower = TempDirGuard::new();
		let merged = TempDirGuard::new();
		write_tree(
			lower.path(),
			&[
				("0002", Entry::File("text")),
				("0003", Entry::File("removed\n")),
				("0004", Entry::File("before\n")),
			],
			UNIX_EPOCH + Duration::from_secs(60),
		);
		write_tree(
			merged.path(),
			&[
				("0001", Entry::File("added\n")),
				("0002", Entry::File("binary\0")),
				("0004", Entry::File("")),
			],
			UNIX_EPOCH + Duration::from_secs(120),
		);
		// One full batch of modifications and a final singleton. Interleaved
		// paths must not consume results belonging to deferred text files.
		let count = BATCH_PAIRS + 5;
		for i in std::iter::once(0).chain(5..count) {
			let path = format!("{i:04}");
			fs::write(lower.path().join(&path), format!("keep\nold {i}\n")).unwrap();
			fs::write(merged.path().join(&path), format!("keep\nchanged {i}")).unwrap();
		}
		let diff = walk_diff_blocking(lower.path(), merged.path()).expect("merge mixed trees");
		assert_eq!(diff.files.len(), count);
		for (i, change) in diff.files.iter().enumerate() {
			let path = format!("{i:04}");
			assert_eq!(change.path, Path::new(&path));
			match i {
				1 => assert_eq!(change.op, ChangeKind::Added),
				2 => assert!(change.diff.is_none()),
				3 => assert_eq!(change.op, ChangeKind::Removed),
				4 => assert!(
					change
						.diff
						.as_deref()
						.unwrap()
						.ends_with("@@ -1 +0,0 @@\n-before\n")
				),
				_ => {
					let expected = format!(
						"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,2 +1,2 @@\n \
						 keep\n-old {i}\n+changed {i}\n\\ No newline at end of file\n"
					);
					assert_eq!(change.op, ChangeKind::Modified);
					assert_eq!(change.diff.as_deref(), Some(expected.as_str()));
				},
			}
		}
	}

	#[test]
	fn empty_sides_use_zero_length_unified_ranges() {
		let mut file =
			FileChange { path: PathBuf::from("text"), op: ChangeKind::Added, diff: None };
		render_single(&mut file, "", "é\n", false, false);
		assert_eq!(
			file.diff.as_deref(),
			Some(
				"diff --git a/text b/text\nnew file mode 100644\n--- /dev/null\n+++ b/text\n@@ -0,0 \
				 +1 @@\n+é\n"
			)
		);
		file.op = ChangeKind::Removed;
		render_single(&mut file, "é", "", false, false);
		assert_eq!(
			file.diff.as_deref(),
			Some(
				"diff --git a/text b/text\ndeleted file mode 100644\n--- a/text\n+++ /dev/null\n@@ -1 \
				 +0,0 @@\n-é\n\\ No newline at end of file\n"
			)
		);
	}

	#[test]
	fn added_symlink_patch_applies_as_symlink() {
		let (target, patch) = apply_plain_diff(&[("keep.txt", Entry::File("keep\n"))], &[
			("keep.txt", Entry::File("keep\n")),
			("link", Entry::Link("data.bin")),
		]);
		assert!(
			patch.contains("diff --git a/link b/link\nnew file mode 120000\n"),
			"added symlink patch must carry the git header before the mode line:\n{patch}"
		);
		assert!(
			!patch.contains("keep.txt"),
			"mtime-only change must not appear in the patch:\n{patch}"
		);
		assert_entry_matches(target.path(), "link", &Entry::Link("data.bin"));
		assert_entry_matches(target.path(), "keep.txt", &Entry::File("keep\n"));
	}

	#[test]
	fn empty_file_changes_apply_without_hunks() {
		let (target, _) =
			apply_plain_diff(&[("removed", Entry::File(""))], &[("added", Entry::File(""))]);
		assert_entry_matches(target.path(), "added", &Entry::File(""));
		assert_absent(target.path(), "removed");
	}

	#[test]
	fn removed_symlink_patch_applies_as_deletion() {
		let (target, patch) = apply_plain_diff(
			&[("keep.txt", Entry::File("keep\n")), ("link", Entry::Link("data.bin"))],
			&[("keep.txt", Entry::File("keep\n"))],
		);
		assert!(
			patch.contains("diff --git a/link b/link\ndeleted file mode 120000\n"),
			"removed symlink patch must carry the git header before the mode line:\n{patch}"
		);
		assert_absent(target.path(), "link");
		assert_entry_matches(target.path(), "keep.txt", &Entry::File("keep\n"));
	}

	#[test]
	fn regular_to_symlink_patch_applies_type_transition() {
		let (target, patch) = apply_plain_diff(&[("entry", Entry::File("payload\n"))], &[(
			"entry",
			Entry::Link("elsewhere"),
		)]);
		// Git's canonical typechange representation is delete + create, in
		// either direction (see `git diff` on a 100644 -> 120000 transition).
		assert!(
			patch.contains("diff --git a/entry b/entry\ndeleted file mode 100644\n")
				&& patch.contains("diff --git a/entry b/entry\nnew file mode 120000\n"),
			"regular-to-symlink patch must emit git's canonical delete + create pair:\n{patch}"
		);
		assert_entry_matches(target.path(), "entry", &Entry::Link("elsewhere"));
	}

	#[test]
	fn symlink_to_regular_patch_applies_type_transition() {
		let (target, patch) = apply_plain_diff(&[("entry", Entry::Link("elsewhere"))], &[(
			"entry",
			Entry::File("payload\n"),
		)]);
		// `git apply` rejects a single 120000 -> 100644 mode transition, so
		// the patch must use git's canonical delete + create representation.
		assert!(
			patch.contains("diff --git a/entry b/entry\ndeleted file mode 120000\n")
				&& patch.contains("diff --git a/entry b/entry\nnew file mode 100644\n"),
			"symlink-to-regular patch must emit git's canonical delete + create pair:\n{patch}"
		);
		assert_entry_matches(target.path(), "entry", &Entry::File("payload\n"));
	}
}
