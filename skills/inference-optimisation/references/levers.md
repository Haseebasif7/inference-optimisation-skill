# Levers on Apple Silicon, by regime, with evidence

This is prior art: what has been tried and measured, and what failed and why. It is not the list of what
you may do. Generate your own hypotheses from the time split first (`discovery.md`), then read this to drop
ideas already rejected for a reason that still holds and to borrow ones that worked. A lever missing here
is not a lever that doesn't exist.

Pick levers by regime, not by model of Mac (see `ceilings.md`):

- **Fit:** does the model fit in the GPU budget, fit only with a higher wired limit, or need SSD streaming?
- **Balance:** is the chip bandwidth-poor (base chips) or bandwidth-rich (Max, Ultra)?

Every number is tagged with its strength: `[measured, n≥6]`, `[prior, n=3]`, `[single A/B, inside noise]`, `[single A/B, n=1]` (outside noise but never repeated around a control), `[vendor claim]`, `[expected, not measured]`. Treat them as priors, not promises. Always re-measure on your machine with control, candidate, control.

Unless marked otherwise, measured numbers come from **MacBook Air M4 (base, 8-core GPU), 16 GB, fanless, macOS 26.3, Nov 2026** ("M4 Air 16 GB"). No Pro, Max or Ultra chip has been measured yet.

Check every engine flag against `--help` before using it; engine versions are in `engines.md`.

## Always first

### Engine choice

The biggest lever on a Mac. Do it before any flag tuning (`engines.md`).

- oMLX vs mlx-lm on the same Qwen3.5-9B 4-bit files: 20.41 vs 17.95 tok/s (+14%), with 2.8 GiB less peak memory `[prior, n=3]`.
- Qwen3.6-35B-A3B: Kapitsa at 2-bit 45.7 tok/s vs Mference at 4-bit ~16 tok/s `[prior, n=3]`. Different quants, so this is an engine-plus-quant result.
- At long context, PolyStrata finished a 64K prompt and Mference did not finish it in 200 min `[prior, n=3]`.

### Prefix / prompt cache for agent loops

Measure both shapes: a branch-off (same document, new question) and an appended turn (previous answer included), which is what agents send. `bench.py` reports `turn2_uncached_tokens` for the second; an engine that does not cache its own answers re-prefills them every turn.

Agents resend a growing conversation. On a Mac, where prefill is hundreds of tok/s, not thousands, a warm prefix is worth more than any decode lever for that workload.

- oMLX SSD prefix cache: 8K follow-up TTFT 61.9 s cold → 2.9 s warm (21×) `[prior, n=3]`.
- PolyStrata: 64K follow-up 1275 s cold → 19 s warm, 64,790 tokens cached, recall correct `[prior, n=3]`.
- Measure it as `warm_ttft_s` and check `cached_tokens` > 0. Some engines disable caching silently for hybrid models.

## When the model does not fit comfortably

These matter most on small-memory Macs, and on any Mac running a model near its GPU budget.

### Fewer bytes (quant)

Decode is bandwidth-bound, so a smaller quant raises the ceiling and can change the regime from "needs streaming" to "fits". Quality is the price: check it with your gates. On the M4 Air 16 GB, a 1-bit mix of Qwen3-Coder-30B-A3B (8.0 GB) decoded at 35.07 tok/s but scored code 2/5 `[prior, n=3]`.

### Wired limit (`iogpu.wired_limit_mb`)

- Raising it lets bigger models stay GPU-resident. It needs sudo, is not persistent, and must be **read back** (bench config `wired_limit_mb`: set, read back, refuse on mismatch, restore at exit).
- Leave headroom for macOS; how much depends on RAM and on what else runs.
- Mference, Qwen3.6-35B-A3B: 15.8 tok/s at 12288 MB vs 14.79 at 0 on the M4 Air 16 GB `[single A/B, inside noise]`.
- On llama.cpp, raising the limit did not prevent a Metal OOM for a file far larger than the budget `[prior, n=3]`.
- Expected to matter less on large-memory Macs, where the default budget already holds the model `[expected, not measured]`.

### Host prompt-cache size (llama.cpp `--cache-ram`)

- The default is large (8192 MiB as of b12479). On the M4 Air 16 GB it caused swap growth and a watchdog kill during multi-request phases. Controlled pair, only this flag changed `[prior, n=3]`:
  - default 8192: killed, swap 0.26 → 4.42 GB, peak 14.1 GB;
  - 512: swap flat, peak 10.8 GB, quality gates unchanged.
- Size it to the headroom left after weights and KV, not to a fixed number. On large-memory Macs a big cache may be a gain for agent loops `[expected, not measured]`.
- Also check `-ctxcp/--ctx-checkpoints` (default 32 copies of recurrent/SWA state on hybrid models). A handful is usually enough; measure memory before and after.

### Context size

Ask for the context you need, not the maximum. KV and state buffers are allocated up front by most engines, and on small-memory Macs they compete with weights. Re-run the needle gate at the new context.

### Partial offload (llama.cpp `-ngl`)

When `-ngl all` gives a Metal OOM, keep some layers on the CPU. On the M4 Air 16 GB this made a 13.6 GB file run that would not load with `-ngl all` `[prior, n=3]`: two different ~13.6 GB 35B-A3B files at `-ngl 34` (of 40) both decoded at about 18.4 tok/s. On one of them (Clover AD-IQ3_XXS-IQ2_S), `-ngl 36` gave 18.38 → 21.48 tok/s (+17%) `[single A/B, n=1]`. Sweep `-ngl` upward until it OOMs, measure each step with controls, and keep the best stable value. `--cpu-moe` / `--n-cpu-moe N` keeps expert weights out of Metal buffers: on unified memory it is a way past the Metal OOM for files much larger than the budget, not a speed lever `[expected, not measured]`. **Add `--no-repack` when the CPU-side experts must stream from the SSD.** By default llama.cpp repacks CPU weights into an ARM-friendly layout, which copies them into anonymous memory. A 22.7 GB Q4_K_M 35B-A3B with `--cpu-moe` on the M4 Air 16 GB went to a 12.7 GiB footprint and +6.3 GB swap during load and was stopped (2026-11-21). The load log warns: "tensor overrides to CPU are used with mmap enabled". Without repacking, the experts stay as file-backed pages the kernel can drop and re-read.

### Load mode (llama.cpp `--load-mode dio` vs `mmap`)

A per-model trade-off. On an over-memory 35B-A3B (13.67 GB) on the M4 Air 16 GB, `dio` cut TTFT 13.0 → 6.0 s and raised decode 18.38 → 21.54 tok/s (+17%, still at `-ngl 34`), but raised swap by 2.3 GB `[single A/B, n=1]`. Combining `dio` with a higher `-ngl` was never tested. Test both, and watch swap growth, not only speed.

### Prefill chunk (`-ub/-b`, engine chunk flags)

- On an over-memory 35B (llama.cpp), `-ub 512` cut swap from 3.0 to 0.77 GB at −2% decode `[prior, n=3]`.
- On streaming engines, a bigger chunk means fewer SSD re-reads, but no more speed once compute-bound (`ceilings.md`).
- Bigger is not always faster: PolyStrata `prompt_batch 2048` was slower at 8K (107 vs 160 tok/s) `[prior, n=3]`.

### Host memory reserve (streaming engines)

Leave the engine's host reserve alone unless you measure. PolyStrata, streamed 35B: default 4 GiB reserve 8.39 tok/s, a patched 1 GiB reserve 6.96, no expert RAM cap 5.30 `[prior, n=3]`. Squeezing macOS makes everything slower.

## When it fits with headroom

These matter most on Pro, Max and Ultra machines, and on any Mac running a model well inside its budget.

### Speculative decoding (MTP, draft models, DFlash-style drafts)

- **Only when the target and the draft both fit.** On llama.cpp over memory at the default wired limit, MTP failed 3 of 3 times with a Metal "Compute error" at warm-up on the M4 Air 16 GB `[prior, n=3]`.
- **Sweep the draft count per chip.** Bandwidth-poor chips pay a high cost per extra draft.
  - Qwen3.5-9B in memory, llama.cpp MTP n=2: 16.80 → 18.63 tok/s (+11%) at 128-token answers, acceptance 0.676 `[prior, n=3]`. For 1024-token answers the gain was about +30%, against the better of two nights' no-MTP baselines (15.58 → 20.58) `[prior, n=3]`. The gain grows with answer length, so measure at the length your workload uses.
  - Qwen3.6-27B dense over memory, MTP n=2: 5.40 → 7.51 tok/s, acceptance 0.64; n=3 added only about 3% more (7.72) `[prior, n=3]`.
  - PolyStrata draft-ahead on a streamed 35B: 8.39 → 13.29 tok/s, acceptance 0.83 `[prior, n=3]`.
  - Upstream data point on an Apple M4: 6.35 → 3.25 tok/s with 3 MTP drafts (from the upstream skill; machine details not recorded).
  - dflash-mlx on an M5 Max: 2.95–4.37× `[vendor claim]`.
  - Inkling 2 Mini IQ3_S, llama.cpp DSpark (0.4 GB draft, n_max 3) on the M4 Air 16 GB: 7.3–8.2 → 11.7 tok/s on code (acceptance ~60%) and 9.6 on prose, only after raising the wired limit to 14 GB; at 12 GB it was a Metal OOM `[smoke, n=1]`. g13's DSpark MTP on the same machine was slower than no draft (16–17 vs 22–23 tok/s) `[smoke, n=1]`.
- **Expected to pay more with more bandwidth** (Max/Ultra), where drafts are cheap relative to the verify step `[expected, not measured]`.
- Hardware-neutral rules still apply (see `methodology.md`): judge per-step time, not acceptance; acceptance depends on content and temperature; prune the draft LM head's vocabulary where the engine allows it; some MTP heads are weak beyond depth 1.

### Concurrency and KV pool sizing

Large-memory Macs do serve several users and long contexts.

- Size the KV pool to N × context deliberately, and prove it with a concurrent full-length soak: N simultaneous requests at full context, each with needles. `bench.py` has no soak phase yet (its cN test uses short prompts), so run this as a separate step.
- For hybrid SSM/GDN models, state slots, not KV tokens, often cap concurrency.
- Slots trade against per-request context: Kapitsa's automatic 3 slots left room for only 1,653 tokens per request on the M4 Air 16 GB `[prior, n=3]`. Check the effective context with a long needle after changing slots.
- Report `c<N>_aggregate` and `c<N>_per_stream`. Expected to become a top lever on Max/Ultra machines `[expected, not measured]`.

### KV cache type

- llama.cpp `-ctk q8_0 -ctv q8_0` is a sensible default on small-memory Macs. MLX engines use one bit width for K and V; Mference is FP16 only.
- q8 K with q4 V (`-ctk q8_0 -ctv q4_0`) is the long-context memory lever on llama.cpp `[expected, not measured]`. Don't quantize K below 8 bit.
- Quantized KV can be slower on models with few KV layers (upstream: 45.4 → 27.0 tok/s on llama.cpp for a model with KV in 16 of 64 layers). Measure decode at depth, not only memory.

### Larger context

Once it fits, more context is a feature, not a speed lever. Prove it: needle at ~50% and ~100%, decode at depth, and a full-context soak if N users are advertised. Decode falls with depth on a Mac: PolyStrata went 8.39 → 4.77 → 3.35 tok/s at short / 32K / 64K `[prior, n=3]`.

### Thinking budget

At 8–16 tok/s, a 2,048-token thinking budget costs minutes per answer. Report "time to final answer" (`final_answer_s`) for thinking runs. Qwen3.6-35B, thinking on, budget 2048, M4 Air 16 GB: median 14.7 s on Mference vs 39 s on PolyStrata `[prior, n=3]`.

## Last

### Engine request path (found by a dry run, mlx-lm 0.32.2)

On OLMoE-1B-7B 4-bit, M4 Air 16 GB on battery (indicative only, `[single A/B, n=1]`): an env-gated patch that sends every request through mlx-lm's single-stream path instead of its batch generator gave c1 decode +0.8% (inside noise) and warm 4K TTFT 0.18 → 0.13 s, with 100% identical outputs (tier 1). It silently disabled the `--prompt-cache-bytes` cap, which is enforced only on the batch path: re-check every gate after a patch, not only the target metric.

### Threads

Use the performance cores only (`-t` = P-core count from `macprobe.py inventory`) when the CPU does real work: CPU-offloaded layers or experts. `-t 4` on the M4 (4P+6E), over-memory run: +2% decode, −4% TTFT `[single A/B, inside noise]`. Expect nothing when everything runs on the GPU.

### Engine code and GPU kernels (any engine)

Flags only choose between paths the engine already has. When the time split says the remaining cost sits
on a path that should not be there, or inside a kernel that is slower than its bytes justify, the lever is
the engine's code. This applies to every engine that runs on Apple Silicon: MLX-based servers (custom
Metal kernels, custom primitives), llama.cpp and its forks (ggml backend ops), Swift/Metal engines (their own
shaders), or anything else. How a kernel is registered, dispatched and tested differs per engine; read its
source and its own tests to learn that, rather than assuming another engine's layout.

**Silent fallbacks come first.** They are usually larger and cheaper to fix than any kernel tuning.
Common shapes, all seen on Macs:

- An op the model needs has no GPU implementation on Metal (it exists for CUDA or CPU), so the engine
  splits the graph, runs that op on the CPU and copies data back and forth every token, or swaps in a
  slower generic path.
- A feature is compiled only for another platform or backend: a preprocessor guard, a build flag, or a
  CUDA-only op that the Mac path replaces with a host round trip.
- A newer, better path exists but is turned off for this model, quant, head size or batch shape.

The signs are in logs, not in flags: graph-split or "unsupported op" lines, CPU busy while the GPU should do
the work, GPU active ratio well below 100% at decode, or a stage that is much slower than its bytes and
FLOPs predict. Before porting, measure what the engine *actually* runs today: the realistic baseline is
its own fallback, not the worst path you can force.

**Before writing anything, check upstream.** Search the engine's open and recently merged PRs and issues
for the op or feature. Someone may already be porting it, and a newer build may already have it. Read
the project's contribution rules too: some ask AI agents not to post duplicate PRs or unsolicited test
reports.

**Proving a kernel change** (tier 1, `discovery.md` section 5: same output):

- Compare against the reference implementation (CPU or the old kernel) at every shape you serve: decode
  rows, prefill batch sizes, head sizes, KV types. Use the engine's own op tests if it has them, plus an
  end-to-end greedy output check and `quality.py compare --tier 1`. A "faster" kernel that is wrong is common.
- Check memory as well as speed. A kernel that gathers or materialises data can need large scratch buffers,
  which may fit at decode (one row) and blow up at prefill (hundreds of rows).
- Keep every change as a diff, gated by an environment variable or flag where possible, so the stock path
  stays one switch away.

Kernel tuning discipline:

- Write a bit-exact or tight-tolerance test against the old kernel at every row count you serve. A "faster" kernel that is wrong is common.
- Profile by stage before picking a kernel. If the dominant kernel is already near the bandwidth ceiling, stop.
- Fusing small kernels rarely helps when the time is inside the big ones.
- **Negative result, M4 8-core GPU:** porting g13's fused Q4-g64 MoE decode kernel (which beats MLX's `affine_gather_qmv` fallback when K % 512 != 0) to 3-bit g64 experts gave the same output (cosine 0.99999) but was 7–19% *slower* per MoE block than MLX's stock 3-bit gather kernel (450–497 vs 418 µs), which was already ~67% of bandwidth. 3-bit unpacking is ALU-bound in a naive kernel; measure the stock kernel's bandwidth share before porting.
- Kernel parameters tuned for one GPU size are often wrong for another; Apple GPUs range from 7 to 80 cores.

Evidence from engine-code work (Qwen4-35B-A3B, IQ2_S / IQ3_XXS GGUF, llama.cpp Metal, M4 Air 16 GB, Dec 2026):

- **Platform guard:** the engine's MoE expert cache read misses with direct I/O only on iOS; macOS fell back to mmap page faults. Widening the guard to all Apple platforms, same output: 7.2 -> 14.9-15.9 tok/s for IQ3_XXS with experts streamed `[single A/B, n=1]`.
- **Backend-only op:** in-graph expert-cache ops existed for CUDA only, so on Metal each MoE layer made a host round trip, about 23 ms per token. IQ2_S with the cache at 16.7 tok/s vs 27 with every expert on the GPU `[single A/B, n=1]`. If a feature leans on a backend-only op, its Mac cost includes the round trips.
- **Missing op, no end-to-end gain:** a sparse-attention selection op had no Metal kernel. A port was exact (op tests plus an identical 200-token greedy hash) and 26.3 vs 14.7 tok/s against a CPU-computed path. But the engine's own fallback (a dense mask that the attention kernel already handled sparsely) ran at the same speed, so the port gave nothing in practice. The gather version also needed ~1.2 GB scratch per prefill batch and hit a Metal OOM `[single A/B, n=1]`.
- **Upstream got there first:** an upstream PR then ported the same op and read the selected rows inside the attention kernel instead of gathering them. On the same Mac: decode unchanged, prefill +13% at 11.7K tokens and +6% at 25.7K, needle 3/3 `[single A/B, n=1]`.

## How the ranking should shift across chip classes

Only the base column is backed by measurements (M4 Air 16 GB, `[prior, n=3]`). The rest is `[expected, not measured]`. Contribute a ledger to change that.

| Lever | Base chip, small RAM | Pro | Max / Ultra, large RAM |
|---|---|---|---|
| Engine choice | first | first | first |
| Prefix cache (agents) | first | first | first |
| Quant / fit levers (wired limit, cache-ram, offload) | critical | often | rarely, unless the model is huge |
| SSD streaming | common for MoE | sometimes | rare |
| Speculative decoding | small gains, low draft count | moderate | larger gains, higher draft counts |
| Concurrency / KV pool | rarely relevant | sometimes | central |
| Cooldown between runs | long (fanless) | shorter | short (fans), still checked |
| Threads | only with CPU offload | same | same |

## Removed from the upstream skill

CUDA/XPU graphs, FP8/INT8 tensor-core GEMMs, XPU kernel thread/tile tuning, compile caches for those stacks, container launches and `gpu_memory_utilization` do not exist on Metal and are not listed here.
