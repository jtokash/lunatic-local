//! RDNA Vulkan and Apple Silicon Metal benchmark & transcription runner for OpenAI Whisper (Large v3 & Large v3 Turbo).

#[cfg(not(feature = "vulkan"))]
fn main() {
    eprintln!("perf_whisper requires Vulkan or Metal");
    std::process::exit(1);
}

#[cfg(feature = "vulkan")]
fn main() -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use lunatic_asr::{load_wav_16k_mono, AsrEngine, ModelFamily, Task, TranscribeOptions};
    use std::path::PathBuf;

    let args: Vec<String> = std::env::args().collect();
    let flag_s = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let flag_u = |k: &str, def: usize| flag_s(k).and_then(|v| v.parse().ok()).unwrap_or(def);
    let has = |k: &str| args.iter().any(|a| a == k);

    if has("--help") || has("-h") || args.len() < 2 {
        println!(
            "Usage: perf_whisper --model <DIR> --wav <FILE> [--lang en|de|fr|...] [--task transcribe|translate] [--quant bf16|f16|q8_0|q5_0|q4_1|q4_0|hybrid_q4|<enc>:<dec>] [--runs N] [--warmup N] [--max-tokens N]"
        );
        return Ok(());
    }

    let model_dir = PathBuf::from(flag_s("--model").context("--model <DIR> required")?);
    let wav_path = PathBuf::from(flag_s("--wav").context("--wav <FILE> required")?);
    let lang = flag_s("--lang");
    let task = flag_s("--task").unwrap_or_else(|| "transcribe".into());
    let quant = flag_s("--quant").unwrap_or_else(|| "q4_1".into());
    let runs = flag_u("--runs", 3).max(1);
    let warmup = flag_u("--warmup", 1);
    let max_tokens = flag_u("--max-tokens", 444);

    let (pcm, dur_s) = load_wav_16k_mono(&wav_path)?;
    if pcm.is_empty() {
        bail!("empty audio file {}", wav_path.display());
    }

    anyhow::ensure!(lunatic_asr::inspect_model(&model_dir)?.is_some_and(|m| m.family == ModelFamily::Whisper), "expected Whisper checkpoint");
    let mut engine = AsrEngine::load(&model_dir, Some(&quant), None)?;
    let opts = TranscribeOptions { language: lang, task: Task::from_str(&task)?, max_tokens, ..Default::default() };

    for _ in 0..warmup {
        let _ = engine.transcribe(&pcm, &opts)?;
    }

    let mut timings = Vec::with_capacity(runs);
    let mut last_text = String::new();
    for _ in 0..runs {
        let (text, tm) = engine.transcribe(&pcm, &opts)?;
        last_text = text;
        timings.push(tm);
    }
    timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    let med = &timings[timings.len() / 2];

    println!("audio: {:.2}s ({} samples @ 16kHz)", dur_s, pcm.len());
    println!(
        "median ({} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks, {:.1} tok/s)",
        runs, med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens, med.dec_tok_s()
    );
    println!("transcript: {last_text}");
    Ok(())
}
