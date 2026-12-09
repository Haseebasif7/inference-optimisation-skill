# Choosing the engine (before any flag tuning)

On a Mac, the engine changes decode speed more than any flag. On one machine, different engines gave up to ~3× different decode on the same model `[prior, n=3]`. Choose the engine first, record why in `PLAN.md`, then tune flags inside it.

Treat this file as a dated starting point, not the full list. Before relying on any fact here, check the engine's current docs, release notes or source; and when the regime is hard (a MoE far over the budget, long context on little RAM), search for engines and forks newer than this file (`discovery.md`, section 6). Patching an engine is allowed as tier-1 or tier-2 work (`discovery.md`, section 5).

Evidence tags used here: `[measured, n≥6]`, `[prior, n=3]`, `[single A/B, inside noise]`, `[single A/B, n=1]`, `[vendor claim]`, `[expected, not measured]`.

Unless marked otherwise, every measured number below comes from one machine: **MacBook Air M4 (base M4, 8-core GPU), 16 GB, 256 GB SSD, fanless, macOS 26.3, measured 2026-11-14 to 2026-11-20**, called "M4 Air 16 GB" below. Most numbers are medians of 3 requests (`[prior, n=3]`). Other chip classes have not been measured.

## Rules that outlive any version

- **Engine facts are dated evidence, not instructions.** These projects change weekly. Check every flag against `ENGINE --help` (or `ENGINE serve --help`) on the machine before writing a config. For example, llama-server's default port has changed, and `--mmap`/`--no-mmap` were replaced by `--load-mode`.
- **Always pass an explicit `--port`** and put the same port in the config's `base_url`. Never rely on a default port.
- **Bind to localhost.** Some engines listen on all interfaces by default (see Kapitsa below).
- **Point at a local model path.** Some engines download a catalog model on first use, which turns a benchmark into a multi-hour download.
- **One engine at a time.** Two engines sharing the GPU and memory budget halve results or swap.
- Record the engine build in the config (`engine_build`) so it lands in every ledger row.

## When the user fixes the engine

Then engine choice is not a lever: say what another engine would likely give (from the table and the evidence below) as a proposal in the report, and climb inside the given engine, where engine patches are allowed if the user's scope permits (`discovery.md`, tiers).

## Decision rule by regime

Get the regime from `scripts/macprobe.py inventory` (GPU budget) and the "fits?" line of `scripts/ceiling.py` (see `ceilings.md`).

| Regime | First engines to try | Why |
|---|---|---|
| **Fits in the GPU budget** with headroom | MLX family (oMLX, mlx-lm) and llama.cpp. For Qwen-family models also Kapitsa. | All run fully on the GPU. Compare them back to back on the same weights where both formats exist. |
| **Fits only with a higher wired limit** | Same engines, plus the wired-limit lever (`levers.md`). | Raising the limit may move the model from swapping to fitting. Leave headroom for macOS. |
| **MoE over the budget, short context** (≲8K) | An expert-streaming engine: Kapitsa (Qwen family, 2-bit), Mference (Qwen3.6 4-bit), or llama.cpp with mmap. | Only the active experts need to be in memory per token. |
| **MoE over the budget, long context** (32K+) | PolyStrata or llama.cpp with mmap. | Some streaming engines re-read every expert for every prefill chunk, so long prompts become SSD-bound (see `ceilings.md`). |
| **Dense model over the budget** | Usually the wrong model for this machine. Try a smaller quant or a smaller model first. | Every weight is read for every token, so the SSD becomes the decode ceiling. |
| **Large memory (Max/Ultra), several users** | Engines with real slots or batching; measure cN, not only c1. | Concurrency and KV pool sizing matter once the model fits easily. `[expected, not measured]` |

Ollama and LM Studio are wrappers over llama.cpp or MLX with their own scheduling and hidden settings. They are fine for users, but for controlled A/B tests, benchmark the underlying engine directly. Apple Neural Engine tools (ANEMLL and similar) only run small models and are reported slower than the GPU; they are out of scope here.

## General-purpose engines

### llama.cpp (Metal)

- **Versions seen:** Homebrew build 12359 and source build 12479 (Nov 2026). Homebrew lagged releases by 100+ builds; build from source when a new architecture needs it: `cmake -B build -DGGML_METAL=ON && cmake --build build -j`.
- **Server (as of b12479, check `--help`):**
  `llama-server -m F.gguf -c CTX -ngl all -fa on -ctk q8_0 -ctv q8_0 -np 1 --port P --jinja --metrics --cache-ram SIZE --load-mode mmap`
- **Strengths:** any GGUF from any uploader; per-request `ignore_eos`; MTP via `--spec-type draft-mtp --spec-draft-n-max N`; prompt cache on by default; mmap lets MoE files larger than RAM run from the page cache.
- **Traps:** the default `--cache-ram` (host prompt cache) is large enough to cause swap on small-memory Macs; `-ctxcp/--ctx-checkpoints` defaults to 32 copies of recurrent/SWA state on hybrid models; Metal OOM shows only as HTTP 500 "Compute error" (`gotchas.md`).
- **M4 Air 16 GB, `[prior, n=3]`:**
  - Qwen3.5-9B Q4_K_M (5.87 GB), in memory: 16.80 tok/s; prefill ~106–110 tok/s from 1K to 32K; peak 10.8 GB with `--cache-ram 512`.
  - Same with MTP n=2: 18.63 tok/s (acceptance 0.676).
  - Qwen3-Coder-30B-A3B UD-TQ1_0 (8.0 GB), in memory: 35.07 tok/s; prefill 231 / 203 / 131 tok/s at 1K / 4K / 16K (b12359).
  - Clover-35B-A3B IQ2_XXS (10.79 GB), over memory via mmap: 29.63 tok/s, TTFT 1K 3.3 s.
  - Cyber-Tiel-35B-A3B UD-Q2_K_XL (12.68 GB), over memory: 30.83 tok/s, TTFT 1K 4.3 s, swap growth 3.0 GB.
  - Cyber-Tiel-35B-A3B UD-IQ3_XXS (13.6 GB), over memory: `-ngl all` hit a Metal OOM at warm-up; `-ngl 34` (of 40) ran at 18.38 tok/s, TTFT 1K 20.3 s.
  - Clover-35B-A3B AD-IQ3_XXS-IQ2_S (13.67 GB), over memory, `-ngl 34`: 18.38 tok/s, TTFT 1K 13.0 s (a separate run; the match with Cyber-Tiel is a coincidence). `-ngl 36` and `--load-mode dio` results are in `levers.md`.
  - Qwen3.6-27B dense UD-IQ2_M (11.0 GB), over memory: 5.40 tok/s, TTFT 1K 27 s; 7.51 with MTP n=2.
- **Example config:** `examples/config-llamacpp-metal.json`.

### mlx-lm

- **Version seen:** 0.32.2 (Nov 2026). Install in a venv: `python3 -m venv .venv && .venv/bin/pip install mlx-lm`.
- **Server:** `python -m mlx_lm server --model PATH --host 127.0.0.1 --port P`. Flags in 0.32.2 (checked with `--help`, Dec 2026): `--prompt-cache-size`, `--prompt-cache-bytes`, `--kv-bits`, `--kv-group-size`, `--quantized-kv-start`, `--prefill-step-size`, `--decode-concurrency`, `--prompt-concurrency`, `--draft-model`, `--num-draft-tokens`, `--pipeline`. No `--max-kv-size`.
- **Traps:**
  - No `ignore_eos`. On Metal OOM the process dies and every later request returns **404**, which a naive bench scores as quality 0.
  - A request whose `model` differs from the served path makes it try to load that model and answer 404, which looks like the OOM case. Put the exact served id (from `/v1/models`) in the config.
  - Seen in 0.32.2 source (Dec 2026, dry run on OLMoE-1B-7B, M4 Air 16 GB on battery, indicative): `--prompt-cache-bytes` is enforced only on the batched request path; with default settings the prompt cache grew to ~7.7 GB over six 4K conversations and the next long prompt hit a Metal OOM. Set `--prompt-cache-bytes` and prove it with a `cache_soak` run.
  - Whether the previous answer is reused on the next turn was inconsistent across two runs (Dec 2026, OLMoE): one saw only the previous prompt cached (3,625 of 3,695 tokens, so the answer was re-prefilled); a bench run with short answers saw 3,007 of 3,033 cached. Cause not established. Check `turn2_uncached_tokens` with your workload's answer lengths.
- **M4 Air 16 GB, `[prior, n=3]`:** Qwen3.5-9B MLX 4-bit: 17.95 tok/s; prefill 4K 130 tok/s (the fastest 9B prefill seen there); peak 15.0 GB; died with Metal OOM at 32K context at the default wired limit.
- **Example config:** `examples/config-mlxlm.json`.

### oMLX

- **Version seen:** 0.8.0rc1 (Nov 2026). `brew tap jundot/omlx && brew install omlx`.
- **Server:** `omlx serve --model-dir DIR --paged-ssd-cache-dir DIR --port P`.
- **Strengths:** SSD-backed prefix cache, which makes warm follow-ups in agent loops cheap; runs MLX MTP builds.
- **Traps:** no `ignore_eos`.
- **M4 Air 16 GB, `[prior, n=3]`:** the same Qwen3.5-9B 4-bit files as mlx-lm: **20.41 tok/s** (+14% vs mlx-lm) at 2.8 GiB less peak memory; 8K conversation follow-up TTFT **2.9 s warm vs 61.9 s cold** (21×).
- **Example config:** `examples/config-omlx.json`.

## Mac-specialised engines

### Kapitsa

- **Version seen:** 0.2.35 (Nov 2026). `brew install nace-ai/tap/kapitsa`.
- **What it is:** hand-written Metal kernels for Qwen 3.5/3.6/3.8, SSD prefix cache, tree speculation (DFlash/DSpark drafts or MTP). Qwen family only.
- **Server (check `kapitsa serve --help`):** `kapitsa serve --model LOCAL_PATH --port P --private --context N --mem-budget GB --prefill-chunk N --spec N --disk-cache --slots 1`.
- **Traps:**
  - It listens on 0.0.0.0 by default; pass `--private`.
  - A catalog model name (e.g. `35b:16gb`) downloads on first use; point at a local path instead.
  - Auto slots silently shrink the per-request context (details in `gotchas.md`). Use `--slots 1` for single-user benchmarks.
  - `kapitsa import x.gguf` refuses files whose imported weights exceed its memory budget, and refuses unsupported architectures.
  - No `ignore_eos`.
- **M4 Air 16 GB, `[prior, n=3]`:** Qwen3.6-35B-A3B UD-IQ2_XXS (10.76 GB): **45.7 tok/s**, TTFT 1K 2.3 s, swap growth 0, peak 14.3 GB. This was the fastest MoE result on that machine. `--slots 1` gave the same speed with the full context.
- **Example config:** `examples/config-kapitsa.json`.

### Mference

- **Version seen:** source build, Nov 2026 (`github.com/NeelM0906/Mference`, `swift build -c release`). No shipped config.
- **What it is:** Swift/Metal, Gated DeltaNet kernels, LFU expert cache with SSD streaming, own 4-bit MLX format. KV is FP16 only.
- **Server:** `MferenceServer --model … --port P --max-context N --prefill-chunk N`.
- **M4 Air 16 GB, `[prior, n=3]`:** Qwen3.6-35B-A3B 4-bit (19.5 GB file): decode 15.8–16.4 tok/s at ~8 GB peak. Prefill falls with depth: 81 / 47 / 12.5 tok/s at 1K / 8K / 32K. A 64K prompt did not finish in 200 min. SSD read was 1.0× / 3.7× / 16.7× the file size at 1K / 8K / 32K, because each prefill chunk re-reads the experts. Doubling the chunk halved SSD reads, but prefill stayed at 12.5 tok/s, so it was compute-bound there. Good for short-context chat, bad for long agent contexts.

### PolyStrata (`strata-poly`)

- **Version seen:** source build, Nov 2026 (`simplexai-labs/PolyStrata`, `./setup.sh`), experimental. It needed a one-line MSL cast fix to compile on macOS 26.3.1: keep such fixes as a diff and call the result a "patched engine". No shipped config.
- **What it is:** an MoE engine with a GPU expert cache, a RAM tier and SSD streaming. OpenAI-compatible HTTP via `serve/server.py`. Flags: `--max-context N` (default 8192), `--ram-experts-mib`, `--vram-reserve-mib`, `--metal-memory balanced`; local GGUF via `--gguf-dir DIR --no-download-models` if the architecture is supported. It picks Q8 KV automatically.
- **M4 Air 16 GB, `[prior, n=3]`:** Qwen3.6-35B-A3B UD-Q4_K_M (22.7 GB), 64K context. It was **the only engine that completed a 64K prompt**: prefill 93 / 160 / 84 / 51 tok/s at 1K / 8K / 32K / 64K (64K TTFT 1275 s). Decode 8.39 tok/s at short depth, 4.77 at 32K, 3.35 at 64K; **13.29 with its draft-ahead (MTP) on** (acceptance 0.83). The warm 64K follow-up took 19 s with 64,790 tokens cached, and recall was correct. Peak 11.7 GB. Its default 4 GiB host-memory reserve beat a smaller reserve (details in `levers.md`).
- **Same machine, re-measured 2026-11-21 under the harness:**
  - **Clean** (page cache purged, no VM): a cold 56,374-token prompt took 949 s (59.4 tok/s), needles 3/3, warm follow-up 102 s with 53,248 tokens reused, decode at 56K depth 3.21 tok/s, short decode 11.17 tok/s, peak footprint 7.4 GiB `[single A/B, n=1]`.
  - **With a Docker VM running** (1.6 GB footprint): every 8K request failed with "not enough unified memory to grow the Metal attention cache" until `--kv-whole` was added. That flag reserves the attention cache for the whole context at load, so a memory squeeze shrinks the expert cache instead of failing the request. With it, short decode was 7.6 tok/s and 8K prefill 153 tok/s.
  - Use `--kv-whole` whenever other software competes for memory.
  - **Warm follow-up granularity:** the cache resumes only from checkpoints, one every 2,048 tokens by default (`--prompt-cache-every`), so up to ~2K tokens are re-read at full depth on every follow-up. That cost ~13 s at 8K and ~100 s at 56K.
  - The expert cache also shrinks mid-run as free host memory falls (e.g. 1,521 → 356 experts within one quick run), which makes decode drift within a run.
  - **Against llama.cpp on the same 22.7 GB file** (Homebrew build 12359, `-ngl all`, experts on the CPU via mmap, `--no-repack`, 64K context, interleaved with PolyStrata controls, 2026-11-21/22):

    | llama.cpp config | Decode (tok/s) | 8K prefill (tok/s) | Condition |
    |---|---:|---:|---|
    | `--cpu-moe`, no MTP | 6.33 | 70 | clean |
    | `--n-cpu-moe 28` + MTP | 2.62 | 29.6 | Docker VM running |
    | PolyStrata controls | 10.9–11.8 | 126–146 | — |

    PolyStrata reads experts in large blocks into a learned cache, while llama.cpp page-faults the CPU-side experts in small random reads. For a MoE file well over RAM on a base chip, start with PolyStrata. llama.cpp's strengths here were a small footprint (2.6–2.9 GiB) and finer prompt-cache reuse (7,285 vs 6,144 of 7,795 tokens). `[single A/B, n=1]` per config.

### g13 (Inkling 2 Mini only)

- **Version seen:** v0.3.1 and v0.3.6 (`gitlab.com/karulab/g13-engine`, its own venv in `~/.local/share/g13`; MLX 0.32.4 with an mlx-lm overlay). A server built for one model family: custom Metal kernels for Inkling 2's looped layers, Q8 KV on its global-attention layers, a DSpark MTP drafter, L1 RAM + L2 SSD prompt cache. Flags: `--ctx`, `--kv q8|fp16`, `--prefill-step`, `--ram-cache GB`, `--disk-cache GB`, `--mtp off|auto`, `--no-vision`, `--port`.
- **M4 Air 16 GB, Inkling 2 Mini q3-bf16 (12.3 GB; 3-bit g64 experts), 2026-12-08 `[single run, n=6 decode samples]`:** decode **24.0–24.6 tok/s** (65% of its 37.6 tok/s ceiling), prefill 115–145 tok/s, appended agent turn on an 8K conversation **1.8 s warm vs 60 s cold** (L2 SSD hit). llama.cpp master on the comparable 11.4 GB GSQ-RCO IQ3_S GGUF reached 7.3–8.5 tok/s (11.7 with DSpark on code), so g13 was **~2.8× faster** on this model.
- **Traps on 16 GB** (`gotchas.md`): the default `--prefill-step 2048`, its 1–2 GiB MLX buffer pool, and mid-prefill L2 checkpoints each pushed the 11 GB process into a macOS jetsam kill (SIGKILL, nothing in its log). v0.3.1's L2 cache never saved (bf16 → NumPy); fixed upstream in 0.3.2. `--mtp auto` was slower than off on 16 GB (16–17 vs 22–23 tok/s) and the first request took 174 s.

### Forks and engines not yet measured

| Engine | What it is | Status |
|---|---|---|
| TurboQuant llama.cpp fork (`TheTom/llama-cpp-turboquant`) | KV types `turbo3` (~3.25 bit) and `turbo4` | Qwen3.5-9B at 64K with q8_0 KV: 16.6 tok/s, swap growth 0 `[prior, n=3]`. turbo3 itself not measured. |
| Clover fork (`Maphist0/llama.cpp-pub`, `dev-self-spec`) | Self-speculation for Clover block-diffusion models | CLI only (`llama-speculative-simple`), not a server. Not measured as a server. |
| dflash-mlx (`pip install dflash-mlx`) | Block-diffusion speculative decoding for Qwen 3.5/3.6 | M5 Max 2.95–4.37× `[vendor claim]`. The ~1B drafter adds memory. |
| mlx-dspark | DSpark/DFlash drafters on MLX | Not measured. |
| llama.cpp `inkling2_loop` | Inkling 2's looped GGUF layout (ISTA-DASLab GSQ-RCO, Unsloth "Mainline_Support") | Needs llama.cpp master from late Nov 2026; Homebrew build 12359 and earlier say `unknown model architecture`. M4 Air 16 GB, IQ3_S: tg 8.5, pp512 120 tok/s (llama-bench). DSpark (`--spec-type draft-dspark -md dspark-...gguf`) needs ~0.8 GiB more for the draft's compute buffer (`--spec-draft-n-ubatch` shrinks it). |
| SwiftLM | MLX Swift server with `--stream-experts` | Not measured. |
| AiiStream Q3.6 | MLX expert streaming for one Qwen3.6-35B-A3B 4-bit build | 16 GB M5: 15.0 tok/s, TTFT ~2.3 s `[vendor claim]`. |

## Does not run on Metal

These appear in the upstream skill (written for CUDA/XPU) but do not apply on a Mac: **vLLM** (CPU-only or experimental on macOS), **SGLang**, **ExLlama/EXL3/TabbyAPI** and **TensorRT-LLM** (no Metal backend). **Docker** on macOS runs a Linux VM with no Metal access, so no containerised GPU serving. Do not port configs or levers from those stacks.
