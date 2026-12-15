use super::{
	Decoder,
	config::{
		KvRow,
		tests::{random_weights, tiny_config},
	},
	cpu::tests::random,
	session::tests::rows_match_fresh_scoring,
	vulkan::{Unavailable, VulkanLlama},
};

const TOLERANCE: f32 = 1e-3;

/// Hardware is optional on ordinary test hosts. A forced Vulkan run must
/// exercise the real decoder, never a CPU fallback.
fn decoder(vocab: usize) -> Option<VulkanLlama> {
	let mut weights = random_weights(&tiny_config(vocab), 5);
	let forced = std::env::var("PI_SMOLLM_DEVICE").as_deref() == Ok("vulkan");
	match VulkanLlama::load(&mut weights) {
		Ok(model) => Some(model),
		Err(error) if !forced && error.is::<Unavailable>() => {
			eprintln!("Skipping Vulkan test: {error:#}");
			None
		},
		Err(error) => panic!("Vulkan setup failed: {error:#}"),
	}
}

#[test]
fn kept_rows_match_cpu_across_chunks_and_trims() {
	// A full second chunk exceeds the old 512 words per token at fused.
	// The last vocabulary row also exercises both projection and reduction
	// tails.
	const VOCAB: usize = 1025;
	let Some(mut gpu) = decoder(VOCAB) else {
		return;
	};
	let mut cpu = random(VOCAB, 5);
	let tokens: Vec<u32> = (0..64).map(|i| i * 31 % VOCAB as u32).collect();
	// Partial then full chunk, skipped chunk then tail, single-token branch.
	for (prefix, input, keep_from) in
		[(0, tokens.as_slice(), 7), (11, &tokens[..53], 35), (33, &[1024][..], 0)]
	{
		gpu.truncate(prefix);
		cpu.truncate(prefix);
		let actual = gpu.forward(input, keep_from).expect("Vulkan");
		let expected = cpu.forward(input, keep_from).expect("CPU");
		assert_eq!(actual.len(), expected.len());
		for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
			assert!((a - b).abs() < TOLERANCE, "prefix {prefix}, output {index}: {a} vs {b}");
		}
	}
}

#[test]
fn invalid_ranges_and_cache_bounds_are_rejected() {
	let Some(mut gpu) = decoder(137) else {
		return;
	};
	assert!(gpu.forward(&[], 0).is_err());
	assert!(gpu.forward(&[1], 1).is_err());
	assert!(gpu.forward(&[137], 0).is_err());
	gpu.forward(&[1, 2], 1).expect("prefill");
	let row = gpu.last_kv().expect("snapshot");
	gpu.truncate(0);
	assert!(gpu.last_kv().is_err());
	assert!(gpu.restore(1, &row).is_err());
	assert!(gpu.restore(0, &KvRow::Host(Box::default())).is_err());
	gpu.restore(0, &row).expect("restore");
	assert!(gpu.forward(&[1; 64], 63).is_err());
	assert!(gpu.last_kv().is_err());
}

#[test]
fn session_branches_match_fresh_cpu_scoring() {
	let Some(gpu) = decoder(137) else {
		return;
	};
	rows_match_fresh_scoring(Box::new(gpu), Box::new(random(137, 5)), TOLERANCE);
}
