//! Worker-backed command output digests with exact `o200k_base` token budgets.

use napi::{JsString, bindgen_prelude::*};
use napi_derive::napi;
use oms_shell::minimizer::digest;

use crate::{js, task, utok};

const DEFAULT_TIMEOUT_MS: u32 = 30_000;
type Mode = js::InlineStr<16>;

/// Inputs to `digestOutput`. Each source is limited to 8 MiB of UTF-8.
#[napi(object, object_to_js = false)]
pub struct DigestOptions<'env> {
	pub text:       JsString<'env>,
	/// Defaults to `delta` with a baseline, `auto` otherwise.
	#[napi(ts_type = "string")]
	pub mode:       Option<Mode>,
	/// Baseline output, compared against `text`.
	pub compare:    Option<JsString<'env>>,
	/// Maximum tokens in the report, including labels (64–16000; default 1200).
	pub budget:     Option<u32>,
	/// One-based group identifier from a previous report on the same input.
	pub group:      Option<u32>,
	/// Zero-based occurrence to start expanding.
	pub offset:     Option<u32>,
	/// Only for automatic shell presentation. Never executed.
	pub command:    Option<JsString<'env>>,
	#[napi(ts_type = "AbortSignal")]
	pub signal:     Option<Unknown<'env>>,
	/// Wall-clock deadline in milliseconds, including queue time (default
	/// 30000).
	pub timeout_ms: Option<u32>,
}

/// A budgeted digest and its coverage of the original output.
#[napi(object)]
pub struct DigestReport {
	pub text:     String,
	pub groups:   u32,
	pub omitted:  u32,
	/// Whether automatic shell presentation may use this report.
	pub eligible: bool,
}

fn source(value: JsString<'_>) -> Result<String> {
	// A UTF-16 unit contributes at most three UTF-8 bytes. Only measure the
	// encoded length separately when the allocation might exceed the cap.
	let units = value.utf16_len()?;
	if units > digest::MAX_INPUT_BYTES
		|| (units > digest::MAX_INPUT_BYTES / 3 && value.utf8_len()? > digest::MAX_INPUT_BYTES)
	{
		return Err(Error::new(Status::InvalidArg, "Digest input exceeds 8 MiB of UTF-8"));
	}
	js::into_string(value)
}

/// Group, compare, or expand command output off the JavaScript thread.
#[napi]
pub fn digest_output(options: DigestOptions<'_>) -> task::Promise<DigestReport> {
	let DigestOptions { text, mode, compare, budget, group, offset, command, signal, timeout_ms } =
		options;
	let ct = task::CancelToken::new(Some(timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS)), signal);
	// JS handles are thread-affine. Pass only owned text or a rejection to the
	// worker.
	let inputs = ct.heartbeat().and_then(|()| {
		Ok((source(text)?, compare.map(source).transpose()?, command.map(source).transpose()?))
	});
	task::blocking("digest_output", ct, move |ct| {
		let (text, compare, command) = inputs?;
		ct.heartbeat()?;
		let options = digest::Options {
			mode: mode.as_deref().unwrap_or("auto"),
			compare: compare.as_deref(),
			budget: budget.unwrap_or(1200),
			group,
			offset: offset.unwrap_or(0),
			command: command.as_deref(),
		};
		let report = digest::digest_with_cancel(
			&text,
			&options,
			|fragment| utok::Encoding::O200kBase.count(fragment),
			|| ct.aborted(),
		);
		ct.heartbeat()?;
		let digest::Report { text, groups, omitted, eligible } =
			report.map_err(Error::from_reason)?;
		Ok(DigestReport { text, groups, omitted, eligible })
	})
}
