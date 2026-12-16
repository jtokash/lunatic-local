# Flint v1.1 NVFP4 on Arc B390 (Linux Vulkan)

For reproducible greedy output, leave `LUNATIC_SUFFIX` unset or set it to `0`. On Linux Xe (8-row cooperative matrices), Flint now requires explicit `LUNATIC_SUFFIX=1` for both prompt lookup and predicted-output bursts. This is a correctness trade-off, not a faster scalar kernel. Other model defaults are unchanged.

```sh
cargo build --release -p lunatic-local --bin perf_flint --bin lunatic-local
m=models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf
b=target/release/perf_flint
target/release/lunatic-local info "$m" --ctx 8192 --slots 1
LUNATIC_SUFFIX=0 "$b" --model "$m" --ctx 8192 --profile-decode
LUNATIC_SUFFIX=0 "$b" --model "$m" --ctx 8192 --prompt-len 512 --iters 256 --spec-stats
# Diagnostic only: expected to fail scalar parity on the tested B390.
LUNATIC_SUFFIX=1 "$b" --model "$m" --ctx 8192 --prompt-len 512 --iters 256 --spec-check
```

## Measurements

At 8192 context `info` estimated 21.22 GiB on a 23.16 GiB heap. The QSC tensors excluding token embeddings, counting 6/256 experts and halving FP32 router bytes for FP16 upload, total about 1.45 GB/step. At 94.7 GB/s that suggests ~65 tok/s before KV, intermediate traffic and dispatch overhead; caches can change actual traffic. Isolated GPU profiling at position 0 measured 23.09 ms/step, including roughly 10 ms dense projections and 6 ms routed experts (categories timed separately). A table-based unpack for 2048×4096 query projections matched scalar tokens but did not consistently improve wall throughput, so the original dispatch stays.

Repeated-text PP512 measured 1,087 tok/s, scalar generation 46.01 tok/s over 256 tokens. Suffix lookup reached 59.03 tok/s with 129/330 accepted, but token index 39 was 7783 instead of 7095. The batched verifier uses FP16 prefill projections, not the scalar Q8 activation path. Even supplying the scalar answer as prediction did not guarantee parity.

Same-process comparison, reset between runs, raw prompts, 128 output tokens each. Default vs forced scalar matched all 384 token IDs. Rates exclude prefill.

| Prompt | Default tok/s | Suffix opt-in tok/s | Matching prefix with opt-in |
|---|---:|---:|---:|
| Tides and lunar cycle explanation | 47.81 | 56.83 | 105/128 |
| Python stable merge sort | 47.72 | 54.68 | 32/128 |
| Repeated PP512 text | 46.01 | 54.08 | 39/128 |

`--ppl README.md --max-tokens 512` measured 51.3173, a scalar smoke test only. `--ctx 32768 --niah --prompt-len 30000 --iters 32` retrieved the exact passphrase from 28,625 actual tokens at 519.4 prefill and 30.30 decode tok/s. The 131072-context estimate was 22.96 GiB of 23.16 GiB, too close to the heap limit to test here.

## Neural drafting

`--n-draft` does not provide Flint MTP. [Flint-DFlash2 GGUF](https://huggingface.co/incoai/Flint-DFlash2-GGUF) is a separate neural drafter. Its [configuration](https://huggingface.co/incoai/Flint-DFlash2/raw/main/config.json) needs hidden states from layers 5, 15, 26, 36 and 46 and an eight-token block. Flint lacks that integration. Correct batched verification is a prerequisite for claiming a lossless speedup, even with perfect draft proposals.
