> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# qwen35-cuda

**Zero-Python, 100% All-in-VRAM Turing (`sm_75`) CUDA Engine for `Qwen3.5-9B` + `Qwen3.5-0.8B` Lossless Speculative Decoding on an 8 GB RTX 2070.**

![qwen35-cuda RTX 2070 Benchmark](qwen35_cuda_rtx2070.png)

Both **`Qwen3.5-9B` (`5.16 GiB` VRAM, 8K INT8 KV + M=512 TC prefill)** and **`Qwen3.5-0.8B` (`0.67 GiB` VRAM, 8K INT8 KV)** live **simultaneously inside 8 GB VRAM** on a 2018 RTX 2070 (with `0.50 GiB` headroom left over!), cold-loading from native ext4 in **`4.32 s`** total (`3.50 s` + `0.82 s`) with **zero PCIe weight streaming**, **`1,124 tok/s`** Turing FP16 Tensor-Core prefill (`7,622 tok/s` on `0.8B`), and **100% bit-exact (`128/128`) greedy parity** against `9B` solo decoding!

---

## Verified Solo RTX 2070 Benchmarks (`max-ctx 8192`, `Q4_K_M`, 128 Generated Tokens)

Hardware: **NVIDIA RTX 2070 (8 GB GDDR6, `sm_75`, measured raw CUDA D2D copy ceiling `302.3 GB/s`)**, zero Python, custom Turing CUDA (`__dp4a` BCF SoA decode + `cublasGemmEx` FP16-in/FP32-acc `HMMA` Tensor-Core prefill).

### 1. Standalone & Speculative Decode (`100% Bit-Exact Greedy Parity`)

| Model / Mode | Task | Short Prefill (`~44 tok`) | Decode | Acceptance (`tok/step`) | Parity vs `9B` Solo |
| :--- | :--- | ---: | ---: | :---: | :---: |
| **`Qwen3.5-0.8B` Solo (CUDA Graph)** | Code-C++17 | **2,923.4 tok/s** (`15.1 ms`) | **284.68 tok/s** | — | Draft model |
| **`Qwen3.5-9B` Solo (CUDA Graph)** | Math-ODE | **387.9 tok/s** (`116.0 ms`) | **53.26 tok/s** (~93% GDDR6 peak!) | — | Reference |
| **`Qwen3.5-9B + 0.8B` Spec (`K=3`)** | **Math-ODE** | 320.6 tok/s | **74.87 tok/s (`1.41×`)** | **90.5% (`3.71 tok/step`)** | **128 / 128 (`100%`)** |
| **`Qwen3.5-9B + 0.8B` Spec (`K=4`)** | Math-ODE | 323.8 tok/s | 73.42 tok/s (`1.38×`) | 81.7% (`4.27 tok/step`) | 128 / 128 (`100%`) |
| **`Qwen3.5-9B` Solo (CUDA Graph)** | Code-C++17 | **385.4 tok/s** (`114.2 ms`) | 52.46 tok/s | — | Reference |
| **`Qwen3.5-9B + 0.8B` Spec (`K=2`)** | **Code-C++17** | 344.2 tok/s | **57.79 tok/s (`1.10×`)** | **60.3% (`2.21 tok/step`)** | **128 / 128 (`100%`)** |
| **`Qwen3.5-9B` Solo (CUDA Graph)** | Prose-Tech | 322.4 tok/s (`114.8 ms`) | **53.21 tok/s** | — | Reference |
| **`Qwen3.5-9B + 0.8B` Spec (`K=2`)** | Prose-Tech | 295.0 tok/s | 48.75 tok/s (`0.92×`) | 45.5% (`1.91 tok/step`) | 128 / 128 (`100%`) |

### 2. Long-Prompt Turing FP16 Tensor-Core Prefill (`PREFILL_CHUNK = 512`, `rel_L2 = 0.0003`)

| Prompt Length | `Qwen3.5-9B` (`Q4_K_M`, `M=8` `__dp4a` before) | **`Qwen3.5-9B` (`TC-HMMA` now)** | Speedup | **`Qwen3.5-0.8B` (`TC-HMMA`)** |
| :--- | ---: | ---: | :---: | ---: |
| **Short Chat (`pp44`)** | `152.0 tok/s` (`289.5 ms`) | **`385.4 tok/s` (`114.2 ms` TTFT!)** | **`2.5×`** | **`2,923.4 tok/s` (`15.1 ms`)** |
| **`pp512`** | `~152 tok/s` (`~3.37 s`) | **`1,124.0 tok/s` (`455.5 ms`)** | **`7.4×`** | **`7,621.6 tok/s` (`67.2 ms`)** |
| **`pp1024`** | `~152 tok/s` (`~6.74 s`) | **`1,062.3 tok/s` (`964.0 ms`)** | **`7.0×`** | **`6,802.6 tok/s` (`150.5 ms`)** |
| **`pp2048`** | `~152 tok/s` (`~13.5 s`) | **`979.2 tok/s` (`2.09 s`)** | **`6.4×`** | **`5,613.9 tok/s` (`364.8 ms`)** |

> **Honest Hardware Insight:** Because `9B` solo already saturates **~93% of this RTX 2070's real GDDR6 bandwidth (`52–53 tok/s`)**, speculative decoding with an `0.8B` draft cleanly wins whenever acceptance exceeds **~50%** (`Math-ODE`: **74.87 tok/s**, `+41%`; `Code-C++17`: **55.20 tok/s**, `+6%`), while open-ended prose (`42.8%` acceptance) runs fastest in **`9B` Solo Graph mode (`53.21 tok/s`)**. Compare also against streaming a 35B MoE over PCIe (`qwen4-cuda` DFlash2: `15.69 tok/s`) — staying 100% all-in-VRAM is **`3.4×–4.8×` faster**!

---

## Turing (`sm_75`) Kernel & Architecture Highlights

1. **Bank-Conflict-Free (BCF) Lane-Indexed SoA K-Quant Kernels (`Q4_K`, `Q5_K`, `Q6_K`):**
   - 4 superblocks/warp with vectorized `LDG.E.128` weight loads and Turing `__dp4a` int8×int8 dot products.
   - Staging `Q8_1` activations in lane-indexed Structure-of-Arrays shared memory (`int4 q0/q1[TILE_M][32]`, `float2 ds0/ds1[TILE_M][32]`) eliminates the 4-way shared-memory bank conflicts of 40-byte `block_q8_1` AoS arrays — hitting **`296 GB/s` (`97.9%` of raw RTX 2070 copy peak)** at `M=1` and **`+50–55%` faster** batched verification (`M=3..7`, exact unrolled `TILE_M=1..7`).
2. **Inline `Q8_1` Activation Fusion:**
   - `add_rmsnorm_q8`, `silu_mul_q8`, `gdn_norm_silu_gate_q8` (Qwen3.5 uses `SiLU(z)` gated RMSNorm on Gated DeltaNet layers), and `attn_gqa_gated_i8_q8` quantize directly into `Q8_1` in registers before writing to GDDR6.
3. **4-Warp Shared-KV INT8 GQA (`4:1`) FlashDecoding (`47.9 dB` SNR):**
   - 4 query warps share a single INT8 K/V head in shared memory per step (`4×` KV bandwidth reduction, `2×` KV VRAM savings for 8K context across both models).
4. **Full CUDA Graph Capture + Exact `< 0.2 ms` DeltaNet State Rollback:**
   - Single-launch CUDA Graphs for `9B` solo decode, zero-sync `K`-step `0.8B` GPU drafting (using `embed_lookup_gpu`, 2-stage 36-SM `argmax_f32`, and device-side `d_pos`), and `M = K+1` batched `9B` verification.
   - Because 75% of Qwen3.5 layers are recurrent Gated DeltaNet (`24/32` on `9B`, `18/24` on `0.8B`), speculative rejections snapshot and replay exact accepted-prefix conv1d + recurrent states in `< 0.2 ms` with `0.00e+00` drift.
5. **Dual-Model 8 GB VRAM Packing:**
   - Keeping `9B`'s untied `token_embd` (`~550 MiB`) in Host RAM frees enough VRAM for both `9B` (`5.00 GiB`) and `0.8B` (`0.59 GiB`, tied GPU embeddings) + 8K INT8 KV caches to coexist comfortably inside 8 GB.

---

## Build, Test & Run

### 1. Build & Run 24/24 Kernel Verification Tests
```bash
make -j8
make test
```

### 2. Download `Qwen3.5-9B` & `Qwen3.5-0.8B` GGUFs (Apache-2.0)
```bash
hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --local-dir ~/models/qwen35
hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf --local-dir ~/models/qwen35
```

### 3. Run Solo, Speculative, Chat, HTTP Server, or Full Benchmark
```bash
# Lossless 9B + 0.8B Speculative Prompt
./qwen35-cuda \
  --model ~/models/qwen35/Qwen3.5-9B-Q4_K_M.gguf \
  --draft ~/models/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf \
  --draft-k 3 --prompt "Solve dy/dx + 2y = e^(-x) step by step."

# Interactive Chat / OpenAI-Compatible Local Server (/v1/chat/completions)
./qwen35-cuda --model ~/models/qwen35/Qwen3.5-9B-Q4_K_M.gguf --draft ~/models/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf --chat
./qwen35-cuda --model ~/models/qwen35/Qwen3.5-9B-Q4_K_M.gguf --draft ~/models/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf --serve 8080

# Full RTX 2070 Benchmark + Bit-Exact Parity Verification
./qwen35-cuda \
  --model ~/models/qwen35/Qwen3.5-9B-Q4_K_M.gguf \
  --draft ~/models/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf \
  --max-ctx 8192 --max-tokens 128 --bench
```

---

## Attribution & License

- **License:** [Apache-2.0](LICENSE) — aligned with upstream [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) and [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B).
- **Upstream References:** GGUF binary format and K-quant block layouts follow [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`MIT`); quantized weights tested from [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) and [`unsloth/Qwen3.5-0.8B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF).
