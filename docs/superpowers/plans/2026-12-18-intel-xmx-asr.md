# Intel XMX ASR implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline.

**Goal:** Run the five speech checkpoints on Xe without changing existing backends. **Stack:** Rust/Vulkan GLSL. **Architecture:** dispatch a dedicated 8×16×16 attention kernel via `pipe_cohere_op_spec`, shared by Whisper; retain existing relative attention for Nemotron. Test first, starting with unsupported-device failure.

- [ ] Extend `crates/kernels/tests/asr_ops.rs` and device checks. Compare tiny inputs, partial tiles and D=64/96/160 against CPU. Wire the Xe shader in `kernels/build.rs`, `kernels/src/cohere_asr.rs` and `model/src/cohere_asr_gpu.rs`.
- [ ] Validate Whisper Turbo on the reference clip and test HTTP.
- [ ] Validate Cohere Nano and Full, including tiled Q4_1 projections.
- [ ] Validate Nemotron 3.5 relative attention and streaming-model transcription.
- [ ] Validate Whisper Large v3. Check all five against normalized reference words and time cold vs cached runs.
- [ ] Align `cli/src/probe.rs` with hardware selection, document scope and timings, run locked release suite and review changes.