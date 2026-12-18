//! Shared benchmark frontend for Cohere and Nemotron.
use anyhow::{Context, Result};
use lunatic_asr::{load_wav_16k_mono, AsrEngine, ModelFamily, TranscribeOptions};
use std::path::Path;

pub fn benchmark(cohere: bool) -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let flag = |key: &str| args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str());
    let num = |key, default| {
        flag(key)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default)
    };
    if args.len() == 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: {} --model <DIR> (--wav <FILE> | --wav-list <TSV>) [--lang en|de|fr|auto] [--quant f16|bf16|q8_0|q5_0|q4_1|q4_0] [--runs N] [--warmup N] [--device N]", args[0]);
        if cohere {
            println!("Cohere: [--mode verbatim|clean] [--max-tokens N] [--quant hybrid|hybrid_q4|q8_q4_1|<enc>:<dec>]");
        }
        return Ok(());
    }
    let dir = Path::new(flag("--model").context("--model <DIR> required")?);
    let family = if cohere { ModelFamily::CohereTranscribe } else { ModelFamily::NemotronAsr };
    anyhow::ensure!(lunatic_asr::inspect_model(dir)?.is_some_and(|m| m.family == family), "expected {} checkpoint", family.as_str());
    let mut opts = TranscribeOptions {
        language: flag("--lang").map(str::to_owned),
        mode: flag("--mode").unwrap_or("verbatim").to_owned(),
        max_tokens: num("--max-tokens", 448),
        ..Default::default()
    };
    let load = || AsrEngine::load(dir, flag("--quant"), flag("--device").map(str::parse).transpose()?);
    if let Some(list) = flag("--wav-list") {
        let lines = std::fs::read_to_string(list).with_context(|| format!("read {list}"))?;
        let mut engine = load()?;
        for line in lines.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let mut fields = line.split('\t');
            let id = fields.next().unwrap_or("");
            opts.language = Some(fields.next().unwrap_or("en").to_owned());
            let (pcm, _) = load_wav_16k_mono(Path::new(fields.next().context("missing WAV path")?))?;
            let (text, tm) = engine.transcribe(&pcm, &opts)?;
            println!("{id}\t{:.2}\t{text}", tm.total_ms);
        }
        return Ok(());
    }
    let path = Path::new(flag("--wav").context("--wav <FILE> or --wav-list <TSV> required")?);
    let (pcm, dur) = load_wav_16k_mono(path)?;
    anyhow::ensure!(!pcm.is_empty(), "empty audio file {}", path.display());
    let mut engine = load()?;
    let mut run = || engine.transcribe(&pcm, &opts);
    for _ in 0..num("--warmup", 1) {
        run()?;
    }
    let runs = num("--runs", if cohere { 3 } else { 5 }).max(1);
    let mut timings = Vec::with_capacity(runs);
    let mut last = String::new();
    for _ in 0..runs {
        let (text, tm) = run()?;
        last = text;
        timings.push(tm);
    }
    timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    let med = &timings[runs / 2];
    let rate = if cohere { format!(", {:.1} tok/s", med.dec_tok_s()) } else { String::new() };
    println!("audio: {dur:.2}s ({} samples @ 16kHz)", pcm.len());
    println!("median ({runs} runs): total={:.2} ms (RTFx={:.1}x) | mel={:.2} ms | enc={:.2} ms ({} frames) | dec={:.2} ms ({} toks{rate})", med.total_ms, med.rtfx(), med.mel_ms, med.enc_ms, med.enc_frames, med.dec_ms, med.n_tokens);
    println!("transcript: {last}");
    Ok(())
}
