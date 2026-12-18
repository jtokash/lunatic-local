# `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on `1× NVIDIA RTX PRO 6000` (`sm_120a`, 96 GB GDDR7) — Silicon Benchmark & Parity Report

## 1. Hardware & Software Environment

- **GPU**: `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120a`, `188` SMs, `97,887 MiB` GDDR7 @ `1,792 GB/s` peak, `600 W` TDP)
- **Driver / Toolkit**: NVIDIA Driver `595.91.07` (CUDA `13.2`), `nvcc 13.1.115` (`V13.1.115`), Ubuntu `24.04` (`x86_64`)
- **Checkpoint**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.94 GiB` on disk across `consolidated-00001..00004.safetensors`, `60,861` tensors, `params.json`, `tekken.json` v15 `262,144` vocab; `95.2B` total / `6.7B` active parameters; `72` sublayers folded into `40` hybrid blocks: `32` 3-Householder `GDP` + `8` `DSA` `fp8_ds_mla` Sparse-MQA, `4` Dense `ClampedReLU2` FFNs + `28` `512`-expert `top-10` Latent `MXFP4` `ShortcutMoE`s + built-in depth-3 `mtp_layers.0`)
- **Binary Invariants (`ldd target/release/lunatic-local`)**: Links **only** `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` (`dlopen("libcuda.so.1")` at runtime; **zero** `cuBLAS`, **zero** `NCCL`, **zero** `libcudart`).

---

## 2. Head-to-Head vs Mistral's Official `Mistral5-NemoChonk-Preview` vLLM Fork

| Engine | Startup (`60,861` tensors) | GPU Weights Footprint | `1M` (`1,048,576`) Context on `1× 96 GB` | `pp4096` Prefill | Plain `M=1` Decode | Speculative `MTP` Decode | HTTP Reasoning (`[THINK]`) | HTTP `BurstEdit` (`"prediction"`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mistral `Mistral5-NemoChonk-Preview` (`vllm 0.1.dev1+g16916ca8d`)** | **Fails at init** | — | — | — | — | — | — | — |
| **`lunatic-local` (`NemoChonkCuda`, `sm_120a`)** | **`10.90 s`** | **`51.93 GiB`** (`50.26 GiB` `--no-draft`) | **Yes (`~58.9 GiB` total VRAM, `222.6 tok/s`)** | **`4,221.3 tok/s`** (`970 ms`) | **`171.3 tok/s`** (`5.84 ms/tok`) | **`228.7 tok/s`** (`100%` SHA-256 `M=1` parity) | **`247.5 tok/s`** (`answer="25"`) | **`407.5 tok/s`** (`296.8 ms` / 121 tok) |

### Why Mistral's vLLM Fork Crashes on `RTX PRO 6000` (`sm_120a`)
Running Mistral's official command (`vllm serve ... --tokenizer-mode mistral --config-format mistral --load-format mistral --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`) on `RTX PRO 6000` (`sm_120a`) terminates during engine initialization with:
```text
File "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", line 184, in __init__
    raise NotImplementedError(f"ML5 MXFP4 CuTe experts: {reason}")
NotImplementedError: ML5 MXFP4 CuTe experts: kernel does not support current device cuda
```
`MistralMxfp4Mxfp8BF16MoEMethod` hard-codes `FlashInferCuteDSLMxfp4Experts` (`SM100`/`SM103` `tcgen05` datacenter `B200`/`B300` only) and explicitly rejects all other MoE backends on Blackwell workstation/consumer `sm_120a` GPUs. `lunatic-local` provides native `sm_120a` support directly from Mistral's unconverted `consolidated-*.safetensors` + `params.json` + `tekken.json` directory.

---

## 3. Optimization Progression & `MTP` Depth Scaling on `RTX PRO 6000` (`tg256`, Greedy `T = 0`)

| Pass / Mode | `pp4096` (`tok/s`) | `tg256` (`tok/s`) | Draft (`ms/rnd`) | Verify (`ms/rnd`) | Accepted (`tok/verify`) | `256`-Token SHA-256 Parity vs Plain `M=1` |
|---|---:|---:|---:|---:|---:|---|
| Baseline v0 (`BF16` GDP/LM-head, `64 B` half-sector MoE, eager `M=4` MTP) | `2,515.1` | `142.1` | `3.65` | `9.89` | `1.92` (`tg128`) | `100%` exact (`b8143f8395761ec6...`) |
| Baseline v0 Plain `M=1` (`--no-draft`) | `2,515.1` | `126.2` | `0.00` | `7.92` | `1.00` | Reference (`b8143f8395761ec6...`) |
| **Final Plain `M=1` (`--no-draft`)** (`1×32` `MXFP8` GDP/LM-head + `128 B` `uint4` MoE + 4-way V-sliced GDP + 4-warp DSA) | **`4,221.3`** | **`171.3`** | `0.00` | **`5.84`** | `1.00` | Reference (`f9c175ed7069bf1c...`) |
| **Final `MTP` Depth 1 (`--n-draft 1`, `M=2` CUDA Graph)** | `4,105.0` | **`228.6`** | **`0.36`** | **`6.44`** | `1.55` | **`100%` exact (`f9c175ed7069bf1c...`)** |
| **Final `MTP` Depth 2 (`--n-draft 2`, `M=3` CUDA Graph)** | `4,105.0` | **`228.7`** | **`0.70`** | **`6.94`** | `1.74` | **`100%` exact (`f9c175ed7069bf1c...`)** |
| **Final `MTP` Depth 3 (`--n-draft 3`, `M=4` CUDA Graph)** | `4,105.0` | **`211.4`** | **`1.04`** | **`7.51`** | `1.80` | **`100%` exact (`f9c175ed7069bf1c...`)** |
| **Final `MTP` Adaptive (`default`, `K ∈ {1,2,3}` EMA)** | **`4,105.0`** | **`227.0`–`247.5`** | **`0.49`** | **`6.62`** | `1.61`–`1.95` | **`100%` exact (`f9c175ed7069bf1c...`)** |

### Silicon Bandwidth Efficiency Analysis
- At `M = 1` (`5.84 ms/tok`), active bytes streamed per token are `1.74 GiB` (`32` GDP `MXFP8`) + `0.14 GiB` (`GDP` `wo`) + `0.22 GiB` (`8` DSA `MXFP8`) + `0.30 GiB` (`4` Dense `MXFP8`) + `0.89 GiB` (`28 × 10` `MXFP4` routed experts) + `0.93 GiB` (`28` shared experts + router/latent projections) + `0.75 GiB` (`MXFP8` `output.weight`) = **`4.97 GiB` (`5.34 GB`)**, sustaining **`914 GB/s` end-to-end across 40 dual-stream blocks** (including norms, recurrences, radix top-2048 indexers, and barriers).
- Incremental `M = 1 -> M = 2 -> M = 3` MoE weight streaming (`+0.87 GiB` per additional verified token across `512` experts) costs only **`+0.60 ms`** (`M = 1 -> 2`) and **`+0.50 ms`** (`M = 2 -> 3`), corresponding to **`1,560–1,740 GB/s` (`87%–97%` of `RTX PRO 6000`'s `1,792 GB/s` physical GDDR7 ceiling)** thanks to `8 × uint4` (`128`-byte full-sector) loads and `8 KiB` shared-memory `100%` SM warp occupancy.

---

## 4. Long-Context (`128K` NIAH & Full `1M` Allocation) and Full HTTP Surface Verification

- **`128K` (`131,072`-token) Needle-in-a-Haystack (`perf_nemochonk --niah 131072`)**:
  - `pass=true | needle_pos=65,534 | prefill=51.50s (2,545.0 tok/s) | total=51.62s | answer="LUNA-7391-BLACKWELL"`
- **Full `1M` (`1,048,576`-token) Context Window (`perf_nemochonk --ctx 1048576 --n-gen 64`)**:
  - Allocates all `8` trunk `528 B` `fp8_ds_mla` + `132 B` FP8 Indexer caches + `mtp_layers.0` cache (`~6.29 GiB` KV/Indexer + `51.93 GiB` weights = `~58.9 GiB / 95.0 GiB` VRAM) in `11.03 s` and decodes at **`222.6 tok/s`**.
- **End-to-End HTTP Endpoints (`lunatic-local serve --ctx 131072`)**:
  - `GET /v1/models`: `200 OK` (`max_model_len: 131072`, `surfaces: ["chat", "decisions", "systemone"]`)
  - `POST /v1/chat/completions` (Cold Rust code, `reasoning_effort: "none"`): **`218.4 tok/s`** (`cached_tokens: 42`)
  - `POST /v1/chat/completions` (`"prediction"` `BurstEdit` refactor): **`407.5 tok/s`** (`121` tokens in `296.8 ms`)
  - `POST /v1/chat/completions` (`reasoning_effort: "high"`, primes `< 100`): **`247.5 tok/s`**, clean `[THINK]...[/THINK]` separation into `reasoning_content`, exact answer `"25"`
  - `POST /v1/chat/completions` (Native Tekken v15 Tool Calling): `finish_reason: "tool_calls"`, `name: "get_weather"`, `arguments: "{\"city\":\"Paris\"}"`
  - `POST /v1/messages` (Anthropic Messages): separated `thinking` + `text` blocks (`"Mars is known as the Red Planet."`)
  - `POST /v1/responses` (OpenAI Responses): `output_text: "Paris"`
  - `POST /v1/systemone`: `is_duplicate.noul = 0.999989`, `owner.choice = "billing"` (`confidence = 1.0`), `urgency.score = 1.999883` (`High = 0.999914`)
  - `POST /v1/decisions`: `can_merge.probability = 0.999999`, `action.choice = "merge"` (`confidence = 0.999997`, `cached_tokens = 152`)

---

## 5. Compiler & Sanitizer Audit (`sm_120a`)

- **`nvcc -arch=sm_120a -Xptxas=-v` (`crates/cuda/cu/nemochonk_ops.cu`)**:
  - **All 20 entry kernels**: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`nc_moe_mxfp4_decode`: `35` regs, `8,192 B` smem; `nc_moe_mxfp4_grouped_tc`: `44` regs, `592 B` smem; `nc_dsa_sparse_mqa`: `48` regs, `4,128 B` smem; `nc_dsa_topk_select`: `40` regs, `1,036 B` smem; `nc_gdp_h3_recur`: `168` regs, `1,296 B` smem; `nc_wide_write_read_rmsnorm`: `47` regs, `96 B` smem).
- **`compute-sanitizer` on `RTX PRO 6000` (`sm_120a`)**:
  - `--tool memcheck`: **`ERROR SUMMARY: 0 errors`** (`nemochonk_kernels` & `nemochonk_parity`)
  - `--tool racecheck`: **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`** (`nemochonk_kernels` & `nemochonk_parity`)
