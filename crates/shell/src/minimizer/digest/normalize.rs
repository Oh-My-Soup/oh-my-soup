//! Volatile fields belong to particular formats. Never substitute numbers,
//! hashes, or addresses across arbitrary text, exception messages, or assertion
//! values.

use std::{borrow::Cow, sync::LazyLock};

use regex::Regex;

use super::Row;

static TIMESTAMP: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r"^[ \t]*\[?(?:[0-9]{4}-[0-9]{2}-[0-9]{2}[T ])?[0-9]{2}:[0-9]{2}:[0-9]{2}",
		r"(?:[.,][0-9]+)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?\]?[ \t]+"
	))
	.unwrap()
});

pub(super) fn without_timestamp(line: &str) -> &str {
	TIMESTAMP
		.find(line)
		.map_or(line, |stamp| &line[stamp.end()..])
}

static CARGO: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"^ *[a-zA-Z0-9_-]+ +v[0-9]+\.[0-9]+\.[0-9]+(?:[-+][a-zA-Z0-9.+-]+)?(?: \(.+\))?$")
		.unwrap()
});

pub(super) fn cargo_step(line: &str) -> Option<&'static str> {
	const STEPS: [&str; 5] = ["Compiling", "Checking", "Documenting", "Fresh", "Downloaded"];
	let (name, package) = line.split_once(' ')?;
	let step = STEPS.into_iter().find(|step| *step == name)?;
	CARGO.is_match(package).then_some(step)
}

// Preserve the operation following a progress counter. In particular, never
// strip the command that follows a Ninja [n/m] prefix or a compiler's finish
// profile.
static COUNTER: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"^(?:\[ *[0-9]+(?:/[0-9]+|%)\]|(?:Progress: +)?[0-9]{1,3}%|Building \[[=> ]+\] +[0-9]+/[0-9]+) *")
		.unwrap()
});
static ELAPSED: LazyLock<Regex> =
	LazyLock::new(|| Regex::new(r" (?:finished in |in )[0-9]+(?:\.[0-9]+)?(?:ms|s|m)$").unwrap());

fn progress(line: &str) -> &str {
	let line = line.trim();
	let body = COUNTER.find(line).map_or(line, |m| &line[m.end()..]);
	ELAPSED.find(body).map_or(body, |m| &body[..m.start()])
}

// Log metadata is only variable in informational records, not failures. Match
// complete labelled fields, never a prefix of a path, quoted value, or status.
static FIELD: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r"(?i-u)^(?:(?:pid|duration_ms|latency_ms|elapsed_ms)=[0-9]+(?:\.[0-9]+)?",
		r"|(?:duration|elapsed|latency|took)=[0-9]+(?:\.[0-9]+)?(?:ns|us|ms|s|m)",
		r"|(?:addr|address|ptr)=0x[0-9a-f]+",
		r"|(?:trace_id|span_id|request_id|request_hash)=[0-9a-f]{8,64})$"
	))
	.unwrap()
});
static DURATION: LazyLock<Regex> =
	LazyLock::new(|| Regex::new(r"^[0-9]+(?:\.[0-9]+)?(?:ns|us|ms|s|m)$").unwrap());
static ACCESS_TIME: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(r"\[[0-9]{2}/[A-Za-z]{3}/[0-9]{4}:[0-9]{2}:[0-9]{2}:[0-9]{2} [+-][0-9]{4}\]").unwrap()
});

fn log_key(line: &str) -> Cow<'_, str> {
	let line = without_timestamp(line);
	if line.contains(" - ") && line.contains(" HTTP/") {
		return ACCESS_TIME.replace(line, "[time]");
	}
	let mut key = String::new();
	let mut copied = 0;
	let mut offset = 0;
	let mut after_duration_label = false;
	for part in line.split_inclusive([' ', '\t']) {
		let word = part.trim_end();
		if word.contains(['"', '\'']) || word.starts_with("msg=") || word.starts_with("message=") {
			break;
		}
		let end = offset + word.len();
		let field = if word.contains('=') && FIELD.is_match(word) {
			word.find('=').map(|at| at + 1)
		} else if after_duration_label && DURATION.is_match(word) {
			Some(0)
		} else {
			None
		};
		if let Some(value) = field {
			if copied == 0 {
				key.reserve(line.len());
			}
			key.push_str(&line[copied..offset + value]);
			key.push('*');
			copied = end;
		}
		after_duration_label = matches!(word, "took" | "in" | "elapsed");
		offset += part.len();
	}
	if copied == 0 {
		Cow::Borrowed(line)
	} else {
		key.push_str(&line[copied..]);
		Cow::Owned(key)
	}
}

// Rust prints the OS thread id between the name and panic header, and optional
// machine addresses + symbol disambiguators in numbered frames. File locations,
// frame names, and all intervening panic/diagnostic text must stay byte-exact.
static RUST_VOLATILE: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r"(?m)^(?:(thread '[^\r\n]*?') \([0-9]+\)( panicked at )|",
		r"([ \t]*[0-9]+: +)(?:0x[0-9a-fA-F]+ - )?([^\r\n]+?)::h[0-9a-f]{16}(\r?$)|",
		r"([ \t]*[0-9]+: +)0x[0-9a-fA-F]+ - )"
	))
	.unwrap()
});

pub(super) fn key(head: Row, raw: &str) -> Cow<'_, str> {
	let key = match head {
		Row::Passed => "passed tests",
		Row::Build(step) => step,
		Row::Progress | Row::Summary => progress(raw),
		Row::Log => return log_key(raw),
		Row::RequestFailure => {
			let request = without_timestamp(raw);
			return ACCESS_TIME.replace(request, "[time]");
		},
		Row::Error | Row::Warning => without_timestamp(raw),
		_ => raw,
	};
	if matches!(head, Row::Panic | Row::Frame | Row::TestOutput) {
		return RUST_VOLATILE.replace_all(key, "$1$2$3$4$5$6");
	}
	Cow::Borrowed(key)
}
