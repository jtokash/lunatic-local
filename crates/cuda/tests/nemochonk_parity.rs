//! End-to-end `NemoChonkCuda` GPU parity tests on synthetic consolidated `NemoChonk` checkpoints:
//!   - 40-style hybrid `GDP` + `DSA` + `Dense` + `LatentShortcutMoE` prefill & `eval_logits` vs CPU reference
//!   - Prefix-cache hit & extension parity
//!   - Plain `M=1` CUDA-Graphed decode vs Depth-3 `MTP` (`M=4`) speculative verification vs `"prediction"` burst
//!   - Reproducible seeded `T > 0` sampling
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::nemochonk_config::{cpu_nemochonk_forward_logits, write_toy_nemochonk_checkpoint};
use cuda::runtime::{init, Device};
use cuda::{CudaOpts, CudaSampleCfg, NemoChonkCuda};

fn gpu_available() -> bool {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    match init().and_then(|_| Device::get(0)) {
        Ok(_) => true,
        Err(e) => {
            if req {
                panic!("CUDA GPU required: {e}");
            }
            false
        }
    }
}

#[test]
fn nemochonk_cuda_prefill_eval_logits_and_prefix_cache_match_cpu() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    let prompt = [1u32, 1001, 1002, 1003, 1004, 1005];

    let cpu_logits = cpu_nemochonk_forward_logits(dir.path(), &prompt)?;
    assert_eq!(cpu_logits.len(), cfg.vocab_size);

    let mut exact_opts = CudaOpts::fast(true);
    exact_opts.disable_fp8_weights();
    let mut runner = NemoChonkCuda::open(dir.path(), 128, 32, exact_opts)?;
    let gpu_logits = runner.eval_logits(&prompt)?;
    assert_eq!(gpu_logits.len(), cfg.vocab_size);

    for (i, (&g, &c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
        let d = (g - c).abs();
        assert!(d <= 6e-2, "logit[{i}] gpu={g} cpu={c} diff={d}");
    }

    // Extend prompt and verify prefix cache reuse matches fresh uncached eval!
    let extended = [1u32, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008];
    let cached_logits = runner.eval_logits(&extended)?;
    assert!(
        runner.last_prefix_hit() >= 5,
        "expected prefix hit >= 5, got {}",
        runner.last_prefix_hit()
    );

    runner.clear_prefix_cache();
    runner.reset()?;
    let fresh_logits = runner.eval_logits(&extended)?;
    for i in 0..cfg.vocab_size {
        assert!(
            (cached_logits[i] - fresh_logits[i]).abs() <= 2e-2,
            "prefix-cached vs fresh logit[{i}] cached={} fresh={}",
            cached_logits[i],
            fresh_logits[i]
        );
    }
    Ok(())
}

#[test]
fn nemochonk_cuda_plain_decode_cudagraph_and_depth3_mtp_are_bit_exact() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let _cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    let prompt = [1u32, 3, 1002, 1005, 1007, 4];

    // 1. Plain M=1 decode (`load_mtp = false`)
    let mut plain = NemoChonkCuda::open(dir.path(), 128, 32, CudaOpts::fast(false))?;
    assert!(!plain.has_draft());
    let mut toks_plain = Vec::new();
    plain.generate_stream(&prompt, 16, None, &mut |t| {
        toks_plain.push(t);
        true
    })?;
    assert_eq!(toks_plain.len(), 16);

    // 2. Depth-3 MTP (`M = 4` target verify + GDP checkpoint rollback)
    let mut mtp = NemoChonkCuda::open(dir.path(), 128, 32, CudaOpts::fast(true))?;
    assert!(mtp.has_draft());
    let mut toks_mtp = Vec::new();
    mtp.generate_stream(&prompt, 16, None, &mut |t| {
        toks_mtp.push(t);
        true
    })?;
    assert_eq!(
        toks_mtp, toks_plain,
        "Depth-3 MTP greedy sequence diverged from plain M=1 decode"
    );
    assert!(mtp.last_spec_stats().rounds > 0);

    // 3. Draft-free `"prediction"` / SuffixHashTable burst verify (seeded with exact future tokens!)
    let mut pred_seed = prompt.to_vec();
    pred_seed.extend_from_slice(&toks_plain);
    plain.clear_prefix_cache();
    plain.reset()?;
    let mut toks_pred = Vec::new();
    plain.chat_stream_with_prediction(&prompt, 16, None, Some(&pred_seed), &mut |t| {
        toks_pred.push(t);
        true
    })?;
    assert_eq!(
        toks_pred, toks_plain,
        "Prediction-seeded burst verify diverged from plain M=1 decode"
    );
    assert!(
        plain.last_spec_stats().accepted >= 6,
        "expected prediction burst draft hits, got {:?}",
        plain.last_spec_stats()
    );
    Ok(())
}

#[test]
fn nemochonk_cuda_seeded_temperature_sampling_is_reproducible() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let _cfg = write_toy_nemochonk_checkpoint(dir.path())?;
    let prompt = [1u32, 1003, 1009, 1012];
    let sample = CudaSampleCfg {
        temp: 0.7,
        top_p: 0.9,
        top_k: 16,
        min_p: 0.0,
    };
    let seed = 777_777u64;

    let mut runner = NemoChonkCuda::open(dir.path(), 128, 32, CudaOpts::fast(true))?;
    let mut run_a = Vec::new();
    runner.generate_stream(&prompt, 12, Some((&sample, seed)), &mut |t| {
        run_a.push(t);
        true
    })?;
    runner.clear_prefix_cache();
    runner.reset()?;
    let mut run_b = Vec::new();
    runner.generate_stream(&prompt, 12, Some((&sample, seed)), &mut |t| {
        run_b.push(t);
        true
    })?;
    assert_eq!(run_a.len(), 12);
    assert_eq!(run_a, run_b, "seeded T>0 MTP sampling must be reproducible");
    Ok(())
}
