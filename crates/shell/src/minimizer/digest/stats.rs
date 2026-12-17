//! Statistics only. Diagnostics and source references belong to the digest
//! renderer.

use std::{collections::BTreeMap, fmt::Write, sync::LazyLock};

use regex::Regex;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

const MAX_FIELDS: usize = 128;
const MAX_SAMPLES: usize = 4096;

#[derive(Default)]
struct Numbers {
	count:   usize,
	min:     f64,
	max:     f64,
	mean:    f64,
	samples: Vec<f64>,
}

impl Numbers {
	fn push(&mut self, value: f64) {
		self.count += 1;
		if self.count == 1 {
			self.min = value;
			self.max = value;
		} else {
			self.min = self.min.min(value);
			self.max = self.max.max(value);
		}
		// The difference of finite numbers of opposite signs can overflow.
		let n = self.count as f64;
		let delta = value - self.mean;
		if delta.is_finite() {
			self.mean += delta / n;
		} else {
			self.mean = self.mean.mul_add(1.0 - n.recip(), value / n);
		}
		if self.samples.len() < MAX_SAMPLES {
			self.samples.push(value);
		} else {
			// Deterministic reservoir sampling; never estimate the count, mean or
			// range.
			let mut hash = (self.count as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
			hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
			let slot = (hash ^ (hash >> 27)) as usize % self.count;
			if slot < MAX_SAMPLES {
				self.samples[slot] = value;
			}
		}
	}

	fn render(&mut self, out: &mut String) {
		let n = self.samples.len();
		if n == 0 {
			return;
		}
		self.samples.sort_unstable_by(f64::total_cmp);
		let median = self.samples[(n - 1) / 2].midpoint(self.samples[n / 2]);
		let p95 = self.samples[n - 1 - n / 20]; // nearest rank
		let _ = write!(
			out,
			" count={} min={:?} median={median:?} p95={p95:?} max={:?} mean={:?}",
			self.count, self.min, self.max, self.mean
		);
		if self.count > n {
			let _ = write!(out, " (quantiles sampled n={n})");
		}
	}
}

// Capture a whole numeric token, not the valid prefix of a malformed float.
static MEASUREMENT: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(concat!(
		r"(?:^|[\s,;(|])(?:([A-Za-z_][A-Za-z0-9_./-]{0,63})(\s*[:=]\s*|\s+))?",
		r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)",
		r"(?:[ \t]*(?:(ns|µs|μs|us|ms|secs?|s|min|h|[kKMGT]?i?B|ops|[kMG]?Hz)(/(?:op|iter|s))?\b|(%)))?",
	))
	.expect("valid measurement regex")
});

fn measurements<'a>(
	line: &'a str,
	groups: &mut BTreeMap<(&'a str, &'a str), Numbers>,
	omitted: &mut usize,
) {
	let mut benchmark = None;
	for caps in MEASUREMENT.captures_iter(line) {
		let token = caps.get(0).unwrap();
		// Do not restart in the middle of a comma-formatted number.
		if token.as_str().starts_with(',')
			&& line[..token.start()].ends_with(|c: char| c.is_ascii_digit())
			&& caps.get(1).is_none()
		{
			continue;
		}
		let end = token.end();
		if line[end..].starts_with(|c: char| !c.is_whitespace() && !",;)]|".contains(c))
			|| (line[end..].starts_with(',')
				&& line.as_bytes().get(end + 1).is_some_and(u8::is_ascii_digit))
		{
			continue;
		}
		let Ok(value) = caps[3].parse::<f64>() else {
			continue;
		};
		if !value.is_finite() {
			continue;
		}
		let label = caps.get(1).map(|m| m.as_str());
		let unit = caps
			.get(4)
			.or_else(|| caps.get(6))
			.map_or("", |m| &line[m.start()..end]);
		if unit.is_empty() && !caps.get(2).is_some_and(|m| m.as_str().contains(['=', ':'])) {
			// Go benchmarks put an iteration count before the time per op.
			benchmark = label.filter(|name| name.starts_with("Benchmark"));
			continue;
		}
		let key = (label.or(benchmark).unwrap_or("value"), unit);
		if groups.len() == MAX_FIELDS && !groups.contains_key(&key) {
			*omitted += 1;
		} else {
			groups.entry(key).or_default().push(value);
		}
	}
}

#[derive(Default)]
struct Field {
	types:  BTreeMap<&'static str, usize>,
	values: BTreeMap<String, usize>,
	other:  usize,
	num:    Numbers,
}

impl Field {
	fn categorical(&mut self, value: &str) {
		if let Some(count) = self.values.get_mut(value) {
			*count += 1;
		} else if self.values.len() < 8 && value.len() <= 64 {
			self.values.insert(value.to_owned(), 1);
		} else {
			self.other += 1;
		}
	}
}

#[derive(Default)]
struct Json {
	fields:  BTreeMap<String, Field>,
	path:    String,
	omitted: usize,
}

impl Json {
	fn record(&mut self, kind: &'static str) -> &mut Field {
		let field = if self.fields.contains_key(&self.path) {
			self.fields.get_mut(&self.path).unwrap()
		} else {
			self.fields.entry(self.path.clone()).or_default()
		};
		*field.types.entry(kind).or_default() += 1;
		field
	}

	fn render(&mut self, out: &mut String) {
		if self.fields.is_empty() {
			return;
		}
		out.push_str("JSON field frequencies\n");
		for (path, field) in &mut self.fields {
			out.push_str(path);
			for (kind, count) in &field.types {
				let _ = write!(out, " {kind}={count}");
			}
			field.num.render(out);
			for (value, count) in &field.values {
				let _ = write!(out, " {value:?}×{count}");
			}
			if field.other > 0 {
				let _ = write!(out, " other={}", field.other);
			}
			out.push('\n');
		}
		if self.omitted > 0 {
			let _ = writeln!(out, "JSON subtrees omitted={}", self.omitted);
		}
	}
}

// Walk arrays as streams, sharing one path buffer. Skipped subtrees do not
// materialize even when a document contains millions of unrelated keys.
struct Node<'a> {
	json:  &'a mut Json,
	depth: usize,
}

impl<'de> DeserializeSeed<'de> for Node<'_> {
	type Value = ();

	fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<(), D::Error> {
		if self.depth > 8
			|| self.json.path.len() > 256
			|| (self.json.fields.len() == MAX_FIELDS
				&& !self.json.fields.contains_key(&self.json.path))
		{
			self.json.omitted += 1;
			de.deserialize_ignored_any(IgnoredAny).map(|_| ())
		} else {
			de.deserialize_any(self)
		}
	}
}

impl<'de> Visitor<'de> for Node<'_> {
	type Value = ();

	fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str("JSON value")
	}

	fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
		#[derive(serde::Deserialize)]
		struct Key<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);
		self.json.record("object");
		let len = self.json.path.len();
		while let Some(Key(key)) = map.next_key::<Key<'de>>()? {
			if key.len() > 128 {
				self.json.omitted += 1;
				map.next_value::<IgnoredAny>()?;
				continue;
			}
			if !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
				self.json.path.push('.');
				self.json.path.push_str(&key);
			} else {
				let _ = write!(self.json.path, "[{key:?}]");
			}
			map.next_value_seed(Node { json: self.json, depth: self.depth + 1 })?;
			self.json.path.truncate(len);
		}
		Ok(())
	}

	fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
		self.json.record("array");
		let len = self.json.path.len();
		self.json.path.push_str("[]");
		while seq
			.next_element_seed(Node { json: self.json, depth: self.depth + 1 })?
			.is_some()
		{}
		self.json.path.truncate(len);
		Ok(())
	}

	fn visit_unit<E>(self) -> Result<(), E> {
		self.json.record("null");
		Ok(())
	}

	fn visit_str<E>(self, value: &str) -> Result<(), E> {
		self.json.record("string").categorical(value);
		Ok(())
	}

	fn visit_bool<E>(self, value: bool) -> Result<(), E> {
		self
			.json
			.record("bool")
			.categorical(if value { "true" } else { "false" });
		Ok(())
	}

	fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<(), E> {
		self.visit_f64(value as f64)
	}

	fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<(), E> {
		self.visit_f64(value as f64)
	}

	fn visit_f64<E>(self, value: f64) -> Result<(), E> {
		self.json.record("number").num.push(value);
		Ok(())
	}
}

fn document(text: &str, json: &mut Json) -> serde_json::Result<()> {
	let mut de = serde_json::Deserializer::from_str(text);
	Node { json, depth: 0 }.deserialize(&mut de)?;
	de.end()
}

pub(super) fn summarize(text: &str) -> Option<String> {
	let text = text.trim();
	let mut json = Json { path: "$".into(), ..Json::default() };
	let mut groups = BTreeMap::new();
	let mut omitted = 0;
	if !text.starts_with(['[', '{']) || document(text, &mut json).is_err() {
		json = Json { path: "$".into(), ..Json::default() };
		for line in text.lines().map(str::trim) {
			if line.starts_with(['[', '{']) && serde_json::from_str::<IgnoredAny>(line).is_ok() {
				// Never report partial fields from a rejected numeric literal.
				document(line, &mut json).ok()?;
			} else {
				measurements(line, &mut groups, &mut omitted);
			}
		}
	}
	let mut out = String::new();
	for ((name, unit), mut numbers) in groups {
		out.push_str(name);
		if !unit.is_empty() {
			let _ = write!(out, " [{unit}]");
		}
		numbers.render(&mut out);
		out.push('\n');
	}
	if omitted > 0 {
		let _ = writeln!(out, "measurements omitted={omitted}");
	}
	json.render(&mut out);
	out.pop()?;
	Some(out)
}

#[cfg(test)]
mod tests {
	use super::summarize;

	#[test]
	fn mixed_units_and_benchmarks() {
		let report = summarize(
			"load=2.1ms size=3MiB\nload=1.9 ms\nload=2s\nBenchmarkRead-8 10000 30 \
			 ns/op\nBenchmarkRead-8 5000 10 ns/op\nelapsed 0.5s\nelapsed 1.5s",
		)
		.unwrap();
		assert!(report.contains("load [ms] count=2 min=1.9 median=2.0 p95=2.1 max=2.1 mean=2.0"));
		assert!(report.contains("load [s] count=1"));
		assert!(report.contains("size [MiB] count=1"));
		assert!(report.contains("BenchmarkRead-8 [ns/op] count=2 min=10.0 median=20.0"));
		assert!(report.contains("elapsed [s] count=2"));
	}

	#[test]
	fn rejects_bad_tokens_and_unstructured_numbers() {
		assert!(summarize("latency=1e999ms a=1..2 b=NaN c=+inf d=3e+ f=1,200ms").is_none());
		assert!(summarize("running 12 tests\nversion 1.2.3\n2026-05-10").is_none());
		let report = summarize("x=-1e308\nx=1e308").unwrap();
		assert!(report.contains("median=0.0"));
		assert!(report.contains("mean=0.0"));
	}

	#[test]
	fn rare_keys_and_mixed_shapes() {
		let report = summarize(
			r#"[{"status":"ok","data":[1,2]},{"status":"ok","data":null},
			     {"status":"error","rare":true,"data":[3]}]"#,
		)
		.unwrap();
		assert!(report.contains("$[] object=3"));
		assert!(report.contains(r#"$[].rare bool=1 "true"×1"#));
		assert!(report.contains("$[].data array=2 null=1"));
		assert!(report.contains("$[].data[] number=3 count=3 min=1.0 median=2.0"));
		assert!(report.contains(r#"$[].status string=3 "error"×1 "ok"×2"#));
	}

	#[test]
	fn ndjson_with_diagnostics_and_depth_limit() {
		let report = summarize(
			"{\"tag\":\"a\"}\nerror: broken connection\n{\"tag\":\"b\",\"deep\":[[[[[[[[1]]]]]]]]}",
		)
		.unwrap();
		assert!(report.contains("$ object=2"));
		assert!(report.contains("$.tag string=2"));
		assert!(report.contains("JSON subtrees omitted=1"));
	}
}
