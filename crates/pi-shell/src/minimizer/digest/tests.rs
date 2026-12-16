use std::{cell::Cell, fmt::Write as _};

use super::{MAX_LINES, Options, digest, digest_with_cancel};

const fn options(mode: &str) -> Options<'_> {
	Options { mode, compare: None, budget: 1200, group: None, offset: 0, command: None }
}

// Count bytes to put a hard, independently observable ceiling on every page.
const fn bytes(text: &str) -> u32 {
	text.len() as u32
}

#[test]
fn first_seen_ids_survive_ranking_filtering_and_exact_deduplication() {
	let input = "opaque 41\nwarning: old\nopaque 42\nopaque 41\nerror: broken";
	let all = digest(input, &options("auto"), bytes).unwrap();
	assert_eq!(all.groups, 4);
	assert!(all.text.starts_with("#4 error"));
	assert!(all.text.contains("#1 other ×2 L1: opaque 41"));
	assert!(all.text.contains("#3 other ×1 L3: opaque 42"));
	let errors = digest(input, &options("errors"), bytes).unwrap();
	assert!(errors.text.starts_with("#4 error"));
	assert!(errors.text.contains("#2 warning"));
	assert_eq!(errors.omitted, 2);
	assert!(!errors.text.contains("opaque"));
	assert!(!errors.eligible);
}

#[test]
fn repeated_build_steps_expand_at_original_lines_and_page_by_occurrence() {
	let mut input = String::new();
	for i in 0..12 {
		let _ = writeln!(input, "Compiling crate_{i} v1.0.0");
	}
	let patterns = digest(&input, &options("patterns"), bytes).unwrap();
	assert_eq!(patterns.groups, 1);
	assert!(patterns.text.contains("×12"));
	assert!(
		patterns
			.text
			.contains("Compiling; sample: Compiling crate_0 v1.0.0")
	);
	let mut page = Options { group: Some(1), offset: 2, budget: 64, ..options("expand") };
	let first = digest(&input, &page, bytes).unwrap();
	assert!(first.text.contains("#1 L3: Compiling crate_2 v1.0.0"));
	assert!(first.text.contains("next offset=3"));
	assert_eq!(first.omitted, 9);
	assert!(bytes(&first.text) <= page.budget);
	page.offset = 3;
	let next = digest(&input, &page, bytes).unwrap();
	assert!(next.text.starts_with("#1 L4: Compiling crate_3 v1.0.0"));
	page.offset = 11;
	let last = digest(&input, &page, bytes).unwrap();
	assert_eq!(last.omitted, 0);
	assert!(!last.text.contains("next offset"));
}

#[test]
fn shared_frames_collapse_only_in_summaries_not_in_original_occurrences() {
	let common = "    at dispatch (app.js:9:2)";
	let input =
		format!("TypeError: one\n{common}\nTypeError: two\n{common}\n    at inner (b.js:7:2)");
	let summary = digest(&input, &options("errors"), bytes).unwrap();
	assert_eq!(summary.groups, 2);
	assert!(summary.text.contains("TypeError: one"));
	assert!(summary.text.contains("TypeError: two"));
	assert!(summary.text.contains("at inner"));
	assert_eq!(summary.text.matches(common).count(), 1);
	assert!(summary.text.contains("1 shared frames omitted"));
	let expand = Options { group: Some(2), ..options("expand") };
	let raw = digest(&input, &expand, bytes).unwrap();
	assert!(raw.text.contains(&format!("TypeError: two\n{common}")));
}

#[test]
fn delta_uses_each_sources_own_id_space_including_overlapping_keys() {
	let old = "error: same\nerror: grows\nerror: gone\nerror: shrinks\nerror: shrinks";
	let new = "error: shrinks\nerror: added\nerror: grows\nerror: grows\nerror: same";
	let delta = Options { compare: Some(old), ..options("auto") };
	let report = digest(new, &delta, bytes).unwrap();
	assert_eq!(report.groups, 5);
	assert!(
		report
			.text
			.starts_with("baseline -> current: 1 new, 2 changed, 1 resolved, 1 unchanged")
	);
	assert!(report.text.contains("new #2 error 0 -> 1 (+1)"));
	assert!(report.text.contains("changed #1 error 2 -> 1 (-1)"));
	assert!(report.text.contains("changed #3 error 1 -> 2 (+1)"));
	assert!(
		report
			.text
			.contains("resolved baseline #3 error 1 -> 0 (-1)")
	);
	assert!(report.text.contains("unchanged #4 error 1 -> 1 (+0)"));
}

#[test]
fn stats_keep_diagnostics_ahead_of_json_distributions() {
	let input = "{\"latency\":3}\nerror: connection lost\n{\"latency\":7}";
	let report = digest(input, &options("stats"), bytes).unwrap();
	assert!(report.text.starts_with("#2 error"));
	assert!(report.text.contains("connection lost"));
	assert!(report.text.contains("JSON field frequencies"));
	assert!(report.text.contains("latency"));
}

#[test]
fn omitted_unique_errors_are_explicit_and_tokenization_is_bounded_by_page_size() {
	let mut input = String::new();
	for i in 0..10_000 {
		let _ = writeln!(input, "error: missing dependency {i}");
	}
	let measured = Cell::new(0);
	let opts = Options { budget: 256, ..options("errors") };
	let report = digest(&input, &opts, |text| {
		measured.set(measured.get() + text.len());
		bytes(text)
	})
	.unwrap();
	assert!(bytes(&report.text) <= opts.budget);
	assert!(measured.get() < input.len());
	assert!(report.omitted > 0);
	assert!(
		report
			.text
			.contains(&format!("{} unique errors", report.omitted))
	);
	assert_eq!(report.text.matches("missing dependency").count() as u32 + report.omitted, 10_000);
}

#[test]
fn oversized_unicode_occurrence_keeps_both_ends_and_advances() {
	let line = format!("error: {}終端", "界".repeat(10_000));
	let input = format!("{line}\n{line}");
	let opts = Options { budget: 128, group: Some(1), ..options("expand") };
	let report = digest(&input, &opts, bytes).unwrap();
	assert!(bytes(&report.text) <= opts.budget);
	assert!(report.text.starts_with("#1 L1: error: "));
	assert!(report.text.contains("bytes]"));
	assert!(report.text.contains("終端"));
	assert!(report.text.contains("next offset=1"));
}

#[test]
fn automatic_presentation_requires_a_simple_log_producer_not_a_data_reader() {
	let log = "error: compilation failed\n".repeat(12);
	let eligible = |input: &str, command: &str| {
		let opts = Options { command: Some(command), ..options("auto") };
		digest(input, &opts, bytes).unwrap().eligible
	};
	assert!(eligible(&log, "RUST_LOG=debug cargo build"));
	assert!(eligible(&log, "custom-server run"));
	assert!(!eligible(&"opaque data\n".repeat(12), "custom-server run"));
	for command in [
		"cargo test | tee out",
		"cargo check && cargo test",
		"cargo test; cargo build",
		"cargo build $(echo x)",
		"cargo check >out",
		"cargo test &",
		"(cargo build)",
		"cargo check --message-format=json",
		"cat log.txt",
		"rg error",
		"git show HEAD:file",
		"source ./env",
		"trap -p",
		"FOO=bar",
	] {
		assert!(!eligible(&log, command), "{command}");
	}
	let mixed = format!("{log}{{\"event\":\"done\"}}");
	assert!(!eligible(&mixed, "cargo test"));
	assert!(
		!digest(&mixed, &options("auto"), bytes)
			.unwrap()
			.text
			.is_empty()
	);
}

#[test]
fn invalid_requests_and_cancelled_or_oversized_sources_never_return_partial_groups() {
	for opts in [
		options("unknown"),
		options("delta"),
		options("expand"),
		Options { budget: 63, ..options("auto") },
		Options { budget: 16_001, ..options("auto") },
		Options { compare: Some("before"), ..options("stats") },
		Options { offset: 1, ..options("auto") },
		Options { group: Some(1), ..options("errors") },
		Options { group: Some(0), ..options("expand") },
		Options { group: Some(2), ..options("expand") },
		Options { group: Some(1), offset: 1, ..options("expand") },
	] {
		assert!(digest("only", &opts, bytes).is_err(), "{opts:?}");
	}
	let mut lines = "\r\n".repeat(MAX_LINES);
	assert_eq!(digest(&lines, &options("auto"), bytes).unwrap().groups, 0);
	lines.push('x');
	let compare = Options { compare: Some(&lines), ..options("delta") };
	assert!(digest("now", &compare, bytes).is_err());
	assert!(digest_with_cancel("data", &options("auto"), bytes, || true).is_err());
}
