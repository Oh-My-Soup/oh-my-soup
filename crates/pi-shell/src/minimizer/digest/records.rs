//! Split output at diagnostic boundaries, not at stack frames or assertion
//! values.

use std::{borrow::Cow, sync::LazyLock};

use regex::Regex;

use super::{Kind, Record, check_cancelled};
use crate::minimizer::primitives;

#[path = "normalize.rs"]
mod normalize;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
	Other,
	Log,
	RequestFailure,
	TypeScript,
	Build(&'static str),
	Progress,
	Passed,
	Summary,
	Warning,
	Error,
	Failure,
	TestOutput,
	Panic,
	Traceback,
	Chain,
	Exception,
	Assertion,
	Expected,
	Actual,
	Frame,
	Snippet,
	FailTail,
}

impl Row {
	const fn kind(self) -> Kind {
		match self {
			Self::Other | Self::Snippet => Kind::Other,
			Self::Log => Kind::Log,
			Self::Build(_) | Self::Progress => Kind::Progress,
			Self::Passed | Self::Summary => Kind::Test,
			Self::Warning => Kind::Warning,
			_ => Kind::Error,
		}
	}
}

static FRAME: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r#"^(?:File "[^"]+", line [0-9]+|at (?:async )?(?:.*:[0-9]+|.*\((?:native|<anonymous>)\))"#,
		r"|[0-9]+: (?:0x[0-9a-fA-F]+ - |[a-zA-Z_][a-zA-Z_0-9]*::|rust_begin_unwind|__rust_begin_short_backtrace))"
	))
	.unwrap()
});

pub(super) fn is_frame(line: &str) -> bool {
	FRAME.is_match(line.trim_start())
}

// Match identifiers, not occurrences of the words "error" or "warning" in
// prose. D9025 is stable even when both the severity and message are translated
// by cl.exe.
static ERROR: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r"(?i-u)(?:^|[ :>\[]|level=)(?:(?:fatal |internal compiler )?error(?:\[[a-z0-9_-]+\])?(?:[:!\] ]|$)",
		r"|fatal[: \]]|panic:|critical[: \]]|(?:ts|lnk|msb)[0-9]{4,5}:|undefined reference to )",
		r"|^(?:failed:|failure:|build failed|ninja: build stopped|(?:g?make)(?:\[[0-9]+\])?: \*\*\*)",
		r"|\b(?:exit (?:code|status)|exited with (?:code|status))[:= ]+-?[1-9][0-9]*\b"
	))
	.unwrap()
});
static WARNING: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"(?i-u)\bD9025\b|(?:^|[ :>\[]|level=)warn(?:ing)?(?:\[[a-z0-9_-]+\])?(?:[:!\] ]|$)")
		.unwrap()
});
static EXCEPTION: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"^(?:Uncaught (?:\(in promise\) )?)?[a-zA-Z_0-9.]*(?:Error|Exception|KeyboardInterrupt|SystemExit)(?:[: ]|$)")
		.unwrap()
});
static ASSERTION: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"(?i-u)^(?:E +)?(?:assert(?:ion(?:error)?)?\b|expect\(|error: expect\()").unwrap()
});
static VALUE: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"(?i-u)^(?:[-+] +)?(?:expected|actual|received|left|right)(?: *[:=]| \()").unwrap()
});
static SNIPPET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:> )?[0-9]+ *\|").unwrap());
static TEST_COUNTS: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(
		r"^(?:[0-9]+ (?:pass|fail|passed|failed|skipped)\b|Test Suites:|Tests:|Test Files |test result:)",
	)
	.unwrap()
});
static FAILED_COUNT: LazyLock<Regex> =
	LazyLock::new(|| Regex::new(r"(?:^| )[1-9][0-9]* fail(?:ed)?\b|^test result: FAILED").unwrap());
static PROGRESS: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"^(?:\[ *[0-9]+(?:/[0-9]+|%)\]|(?:Progress: +)?[0-9]{1,3}%(?: |$)|Building \[|Finished (?:`|dev |release |test ))")
		.unwrap()
});
static SERVER: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r"(?i)^(?:(?:[a-z0-9_.-]+\[[0-9]+\]:? +)?(?:\[|level=|\[pid [0-9]+\] +)?(?:info|debug|trace|notice|verbose)\b|",
		r#"(?:[0-9a-f.:]+ - [^ ]+ \[[^\]]+\] ")?(?:get|post|put|delete|patch|head|options) /)"#
	))
	.unwrap()
});
static HTTP_FAILURE: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(
		r#"(?i)\b(?:get|post|put|delete|patch|head|options) [^ ]+ (?:HTTP/[0-9.]+"? )?[45][0-9]{2}\b"#,
	)
	.unwrap()
});

fn test_row(line: &str) -> Option<Row> {
	if line.starts_with("test ") {
		if line.ends_with(" ... ok") {
			return Some(Row::Passed);
		}
		if line.ends_with(" ... FAILED") {
			return Some(Row::Failure);
		}
	}
	if line.starts_with("---- ") && line.ends_with(" stdout ----") {
		return Some(Row::TestOutput);
	}
	if line.starts_with("(fail) ") {
		return Some(Row::FailTail);
	}
	if line.starts_with(['✕', '✗', '×', '✖', '●'])
		|| line.starts_with("FAIL ")
		|| line.starts_with("FAILED ")
		|| line.starts_with("--- FAIL:")
		|| line.starts_with("not ok ")
		|| (line.contains(".py::") && line.contains(" FAILED"))
	{
		return Some(Row::Failure);
	}
	if line.starts_with(['✓', '✔', '√'])
		|| line.starts_with("(pass) ")
		|| line.starts_with("PASS ")
		|| line.starts_with("--- PASS:")
		|| line
			.strip_prefix("ok ")
			.is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()))
		|| (line.contains(".py::") && line.contains(" PASSED"))
	{
		return Some(Row::Passed);
	}
	if TEST_COUNTS.is_match(line) {
		return Some(if FAILED_COUNT.is_match(line) {
			Row::Error
		} else {
			Row::Summary
		});
	}
	None
}

fn classify(line: &str) -> Row {
	if SNIPPET.is_match(line) {
		return Row::Snippet;
	}
	if let Some(row) = test_row(line) {
		return row;
	}
	if line.starts_with("thread '") && line.contains(" panicked at ") {
		return Row::Panic;
	}
	if line.starts_with("Traceback (most recent call last):") {
		return Row::Traceback;
	}
	if line.starts_with("During handling of the above exception,")
		|| line.starts_with("The above exception was the direct cause")
		|| line.starts_with("Caused by:")
	{
		return Row::Chain;
	}
	if is_frame(line) || line == "stack backtrace:" {
		return Row::Frame;
	}
	if ASSERTION.is_match(line) {
		return Row::Assertion;
	}
	if let Some(label) = VALUE.find(line) {
		let name = label.as_str().trim_start_matches(['-', '+', ' ']);
		return if name.starts_with(['E', 'e', 'L', 'l']) {
			Row::Expected
		} else {
			Row::Actual
		};
	}
	if line.starts_with(['|', '^', '~'])
		|| line.starts_with("= ")
		|| line.starts_with("note:")
		|| line.starts_with("help:")
	{
		return Row::Other;
	}
	if line.contains(" - error TS") {
		return Row::TypeScript;
	}
	if EXCEPTION.is_match(line) {
		return Row::Exception;
	}
	if ERROR.is_match(line) {
		return Row::Error;
	}
	if WARNING.is_match(line) {
		return Row::Warning;
	}
	if HTTP_FAILURE.is_match(line) {
		return Row::RequestFailure;
	}
	if let Some(step) = normalize::cargo_step(line) {
		return Row::Build(step);
	}
	if PROGRESS.is_match(line) {
		return Row::Progress;
	}
	if SERVER.is_match(normalize::without_timestamp(line)) {
		return Row::Log;
	}
	Row::Other
}

struct Pending {
	start: usize,
	end:   usize,
	line:  usize,
	head:  Row,
	tail:  Row,
}

impl Pending {
	fn continues(&self, row: Row, line: &str, indented: bool) -> bool {
		if self.head == Row::Snippet {
			// Bun prints the source and caret *before* `error: expect(...)`.
			return matches!(row, Row::Snippet | Row::Assertion | Row::Error | Row::Exception)
				|| line.starts_with(['|', '^']);
		}
		if !matches!(self.head.kind(), Kind::Error | Kind::Warning) || self.tail == Row::FailTail {
			return false;
		}
		if self.tail == Row::Traceback {
			// Python's final line is an exception class (including user-defined
			// classes).
			return indented
				|| matches!(row, Row::Frame | Row::Exception | Row::Assertion | Row::Other);
		}
		match row {
			Row::Frame | Row::Chain | Row::Actual | Row::FailTail => true,
			Row::Snippet => self.tail != Row::Frame,
			Row::Expected => !matches!(self.tail, Row::Expected | Row::Actual | Row::Frame),
			Row::Traceback => matches!(self.tail, Row::Chain | Row::Failure | Row::TestOutput),
			Row::Panic => self.tail == Row::TestOutput,
			Row::Assertion | Row::Exception => {
				matches!(self.tail, Row::Panic | Row::Failure | Row::TestOutput | Row::Chain)
			},
			Row::Error => self.tail == Row::Chain || (indented && self.tail == Row::Failure),
			Row::Other => {
				indented
					|| self.tail == Row::Panic
					|| line.starts_with(['|', '^', '~', '❯'])
					|| line.starts_with("-->")
					|| line.starts_with(":::")
					|| line.starts_with("note:")
					|| line.starts_with("help:")
					|| line.starts_with("- ")
					|| line.starts_with("+ ")
					|| (self.head == Row::TypeScript
						&& line
							.split_once(' ')
							.is_some_and(|(n, _)| n.bytes().all(|b| b.is_ascii_digit())))
			},
			_ => false,
		}
	}

	fn extend(&mut self, row: Row, indented: bool, end: usize) {
		self.end = end;
		if self.head == Row::Snippet && row.kind() == Kind::Error {
			self.head = row;
		}
		if self.tail == Row::Traceback {
			if !indented && row != Row::Frame {
				self.tail = Row::Exception;
			}
		} else if !matches!(row, Row::Other | Row::Snippet) || self.tail == Row::Panic {
			self.tail = row;
		}
	}

	fn finish(self, text: &str) -> Record<'_> {
		let raw = &text[self.start..self.end];
		Record { kind: self.head.kind(), raw, key: normalize::key(self.head, raw), line: self.line }
	}
}

/// The engine caps input bytes and physical lines before entering this
/// streaming scan. Empty separators are retained only inside a block, via its
/// original byte range.
pub(super) fn records<'a>(
	text: &'a str,
	cancelled: &impl Fn() -> bool,
	mut emit: impl FnMut(Record<'a>),
) -> Result<(), String> {
	let mut pending: Option<Pending> = None;
	let mut offset = 0;
	let mut line = 0usize;
	for part in text.split_inclusive(['\r', '\n']) {
		let start = offset;
		offset += part.len();
		if part == "\n" && start > 0 && text.as_bytes()[start - 1] == b'\r' {
			continue;
		}
		if line.is_multiple_of(1024) {
			check_cancelled(cancelled)?;
		}
		line += 1;
		let raw = part.strip_suffix(['\r', '\n']).unwrap_or(part);
		let visible = if raw.contains('\x1b') {
			Cow::Owned(primitives::strip_ansi(raw))
		} else {
			Cow::Borrowed(raw)
		};
		let content = visible.trim();
		if content.is_empty() {
			continue;
		}
		let indented = visible.starts_with([' ', '\t']);
		let row = classify(content);
		let end = start + raw.len();
		if let Some(block) = &mut pending
			&& block.continues(row, content, indented)
		{
			block.extend(row, indented, end);
			continue;
		}
		if let Some(block) = pending.replace(Pending { start, end, line, head: row, tail: row }) {
			emit(block.finish(text));
		}
	}
	if let Some(block) = pending {
		emit(block.finish(text));
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn parse(text: &str) -> Vec<Record<'_>> {
		let mut result = Vec::new();
		records(text, &|| false, |record| result.push(record)).unwrap();
		result
	}

	#[test]
	fn compiler_locations_and_codes_are_identity_even_with_color_and_crlf() {
		let first = "\x1b[31merror[E0382]\x1b[0m: moved value\r\n --> src/lib.rs:7:2\r\n  |\r\n7 | \
		             f(x)\r\n  |   ^";
		let text = format!(
			"\r\n{first}\r\n\r\nerror[E0382]: moved value\r\n --> src/lib.rs:8:2\r\nsrc/a.ts(4,3): \
			 error TS2304: Cannot find name 'x'.\r\nsrc/a.ts(4,3): error TS2552: Cannot find name \
			 'x'.\r\nsrc/a.ts:9:2 - error TS2322: Type mismatch\r\n\r\n9 const x = 1\r\n  ~~~~~"
		);
		let result = parse(&text);
		assert_eq!(result.len(), 5);
		assert!(result.iter().all(|r| r.kind == Kind::Error));
		assert_eq!(result[0].line, 2);
		assert_eq!(result[0].raw, first);
		assert_eq!(result[1].line, 8);
		assert_ne!(result[0].key, result[1].key);
		assert_ne!(result[2].key, result[3].key);
		assert!(result[4].raw.ends_with("\r\n\r\n9 const x = 1\r\n  ~~~~~"));
	}

	#[test]
	fn compiler_warnings_do_not_hide_failed_build_commands() {
		let result = parse(concat!(
			"cl : 命令行 warning D9025 : 正在重写“/MD”(用“/MT”)\n",
			"cl : Befehlszeile Warnung D9025 : '/MD' wird durch '/MT' überschrieben\n",
			"1>C:\\src\\lib.cpp(7,3): error C2065: 'x': undeclared identifier\n",
			"error: failed to run custom build command for `native`\n\n",
			"Caused by:\n  process didn't exit successfully: `build-script` (exit status: 101)\n",
			"process exited with code 1\nprocess exited with code 2\n"
		));
		assert_eq!(result.len(), 6);
		assert!(result[..2].iter().all(|r| r.kind == Kind::Warning));
		assert!(result[2..].iter().all(|r| r.kind == Kind::Error));
		assert!(result[3].raw.ends_with("(exit status: 101)"));
		assert_ne!(result[4].key, result[5].key);
	}

	#[test]
	fn rust_panic_discards_only_thread_and_symbol_noise() {
		let panic = |pid, actual, address, hash| {
			format!(
				"---- parser stdout ----\n\nthread 'parser' ({pid}) panicked at \
				 src/lib.rs:7:3:\nassertion `left == right` failed\n  left: {actual}\n right: \
				 0x1234\nstack backtrace:\n   0: 0x{address} - parser::run::h{hash}\n             at \
				 src/lib.rs:7:3"
			)
		};
		let a = panic(82, "0x1235", "7fff1234", "0123456789abcdef");
		let b = panic(92, "0x1235", "7aaa5678", "fedcba9876543210");
		let c = panic(92, "0x1236", "7aaa5678", "fedcba9876543210");
		let text = format!("{a}\n\n{b}\n\n{c}");
		let result = parse(&text);
		assert_eq!(result.len(), 3);
		assert_eq!(result[0].raw, a);
		assert_eq!(result[0].key, result[1].key);
		assert_ne!(result[1].key, result[2].key);
		assert!(result[0].key.contains("at src/lib.rs:7:3"));
	}

	#[test]
	fn traceback_chains_stop_before_the_next_exception() {
		let python = concat!(
			"Traceback (most recent call last):\n  File \"main.py\", line 7, in read\n",
			"    data[key]\nKeyError: 'field'\n\n",
			"The above exception was the direct cause of the following exception:\n\n",
			"Traceback (most recent call last):\n  File \"main.py\", line 12, in run\n",
			"    raise BadInput(key) from e\nBadInput: field"
		);
		let js = "TypeError: bad argument\n    at run (src/main.ts:8:5)\n    at async src/cli.ts:4:2";
		let text = format!("{python}\n{js}\nTypeError: bad argument\n    at run (src/main.ts:9:5)");
		let result = parse(&text);
		assert_eq!(result.len(), 3);
		assert_eq!(result[0].raw, python);
		assert_eq!(result[1].raw, js);
		assert_ne!(result[1].key, result[2].key);
	}

	#[test]
	fn bun_failure_keeps_source_assertion_and_test_name() {
		let first = concat!(
			"17 | expect(value).toBe(404)\n                   ^\n",
			"error: expect(received).toBe(expected)\n\nExpected: 404\nReceived: 500\n",
			"    at test (api.test.ts:17:14)\n(fail) api > missing [0.71ms]"
		);
		let text = format!("{first}\nExpected: 404\nReceived: 503\nExpected: 410\nReceived: 503");
		let result = parse(&text);
		assert_eq!(result.len(), 3);
		assert_eq!(result[0].raw, first);
		assert!(result.iter().all(|r| r.kind == Kind::Error));
		assert_ne!(result[1].key, result[2].key);
	}

	#[test]
	fn repeated_work_groups_without_losing_input_offsets() {
		let result = parse(concat!(
			"   Compiling serde v1.0.210\n   Compiling clap v4.5.0\n",
			"test parser ... ok\n(pass) api > healthy [0.10ms]\n",
			"test parser ... FAILED\n[1/3] Building objects\r[2/3] Building objects\r",
			"[3/3] Linking\n"
		));
		assert_eq!(result.len(), 8);
		assert_eq!(result[0].key, result[1].key);
		assert_eq!(result[2].key, result[3].key);
		assert_eq!(result[4].kind, Kind::Error);
		assert_eq!(result[5].key, result[6].key);
		assert_ne!(result[6].key, result[7].key);
		assert_eq!(result[7].line, 8);
	}

	#[test]
	fn server_fields_do_not_erase_request_status_or_diagnostic_values() {
		let result = parse(concat!(
			"2026-01-02T11:04:32Z INFO pid=92 GET /api 200 took 3ms addr=0x37 trace_id=abcdef01\n",
			"2026-01-02T11:04:33Z INFO pid=98 GET /api 200 took 5ms addr=0x47 trace_id=abcdef02\n",
			"GET /api 500 1ms\nGET /api 503 1ms\n",
			"[11:04:32] ERROR expected pid=92\n[11:04:33] ERROR expected pid=92\n",
			"[11:04:34] ERROR expected pid=93\n",
			"release 1.2.3 pid=42 hash=abcdef12\nrelease 1.2.3 pid=43 hash=abcdef13"
		));
		assert_eq!(result.len(), 9);
		assert_eq!(result[0].kind, Kind::Log);
		assert_eq!(result[0].key, result[1].key);
		assert_eq!(result[2].kind, Kind::Error);
		assert_ne!(result[2].key, result[3].key);
		assert_eq!(result[4].key, result[5].key);
		assert_ne!(result[5].key, result[6].key);
		for r in &result[7..] {
			assert_eq!(r.kind, Kind::Other);
			assert_eq!(r.key, r.raw);
		}
	}
}
