# Computing theoretical ceilings on Apple Silicon

Measure the machine; don't trust the spec sheet. `scripts/hwmeasure.py --json` measures memory bandwidth (large buffer copy) and matmul throughput (4096³ and 8192³; the larger shows clock and thermal drop). It uses MLX when it can be imported. Without MLX it falls back to a CPU-side copy and labels the result as CPU-side; a CPU-side number is not a GPU ceiling, so install MLX in a venv before trusting it. With `--ssd-file PATH` it also times a cold read of a large file, for the SSD ceilings below.

Its JSON uses the keys `ceiling.py` reads (`bandwidth_gbs`, `peak_tflops`, `ssd_gbs`). Merge it with the model description:

```bash
python3 scripts/hwmeasure.py --json --ssd-file /path/to/model.gguf > hw.json
python3 scripts/ceiling.py model.json --hw hw.json
```

Practical ceilings below assume about 100% of *measured* bandwidth and about 50% of measured peak FLOPs.

Evidence tags: `[measured, n≥6]`, `[prior, n=3]`, `[single A/B, inside noise]`, `[single A/B, n=1]`, `[vendor claim]`, `[expected, not measured]`. "M4 Air 16 GB" means MacBook Air M4 (base, 8-core GPU), 16 GB, 256 GB SSD, fanless, macOS 26.3, measured Nov 2026.

## Orientation: spec memory bandwidth by chip

Apple's published figures, **spec only**. Measured copy bandwidth is usually lower, so measure. Use this table only to guess the regime before `hwmeasure.py` has run.

| Family | Base | Pro | Max | Ultra |
|---|---:|---:|---:|---:|
| M1 | 68 GB/s | 200 | 400 | 800 |
| M2 | 100 | 200 | 400 | 800 |
| M3 | 100 | 150 | 300–400 (by GPU bin) | 819 |
| M4 | 120 | 273 | 410–546 (by GPU bin) | — |
| M5 | 153 | check Apple's spec page | check Apple's spec page | — |

There is deliberately no compute column. GPU throughput depends on the GPU core count (which varies inside a tier) and on clocks under sustained load, which differ between fanless and fan-cooled machines. Measure it; treat any spec FLOPS figure only as rough orientation.

Intel Macs are out of scope.

## The GPU budget

On unified memory, the GPU can only use as much memory as the wired limit allows.

- `sysctl -n iogpu.wired_limit_mb` reads it. **0 means the macOS default**, a fraction of RAM that macOS picks.
- `scripts/macprobe.py inventory` reports `gpu_budget_mb` and `gpu_budget_source`:
  - `wired_limit`: read from a non-zero `iogpu.wired_limit_mb`;
  - `macos_default_estimate`: the limit is 0, and the value is an **estimate** of the macOS default. Treat it as a planning number. The value read back during a run is what counts.
- It can be raised with `sudo sysctl iogpu.wired_limit_mb=N`. The change is not persistent and resets on reboot. Leave headroom for macOS and the engine's host-side memory. The headroom needed grows with what else runs on the machine, so check `macprobe.py inventory` for background processes first.
- Data point, M4 Air 16 GB `[prior, n=3]`: about 10.67 GiB (10922 MB) usable by Metal at the default; macOS started swapping hard above about 13.5 GB total.

## Which regime are you in?

`ceiling.py` prints a "fits?" line from `weights_gb + KV × streams + runtime_gb` against `gpu_budget_gb`:

1. **Fits:** everything is GPU-resident inside the current budget. Decode is bandwidth-bound; the classic ceiling applies.
2. **Fits with a higher wired limit:** it would fit under a raised limit that still leaves macOS headroom. Raise it, read it back, re-measure.
3. **Needs streaming:** weights exceed any safe budget. Only works for models where a small part of the weights is read per token (MoE), and the SSD becomes part of the ceiling.

The second axis is **balance**: how much bandwidth the chip has relative to its compute and to the models it is asked to run. Base chips are bandwidth-poor and usually short of memory; Max and Ultra chips have several times the bandwidth and often fit the model with room for several streams. The regime, not the model of Mac, decides which levers come first (`levers.md`).

## Decode (memory bound)

Bytes read per target forward at short context:

```
B_target = dense_weight_bytes                    # attention / linear-attention, shared experts, router, norms
         + expert_bytes × (top_k / n_experts)    # MoE: only routed experts are read
         + lm_head_bytes                         # often 10–25% of the total on large vocabularies!
         + kv_bytes_per_token × context          # grows with context; dominates at long context
         + recurrent_state_bytes × 2             # SSM / GDN state read + write, if hybrid
```

**Count bytes actually read per token, not the file size.**

- Use the checkpoint's tensor sizes, which already include quantization. Don't use parameter count × bits. For a GGUF, `scripts/gguf_sizes.py MODEL.gguf [--json]` reads them from the header (it works on a partial download with `--size`) and prints the `ceiling.py` keys, with the input embedding left out of the per-token bytes.
- The **input embedding table is not read per token**: only one row is looked up. Leave it out (unless embeddings are tied, in which case the LM head reads it once).
- A **vision tower** or other unused component in the file is not read during text decode.
- Divide by **measured** bandwidth, not spec.

- **Looped (recurrent-depth) models read some blocks several times per token.** Inkling 2 runs blocks 6–17 three times (48 passes from 24 blocks), so their dense and expert bytes count three times: 3.0 GB per token for an 11.4 GB IQ3_S file, not the 1.56 GB a one-pass count gives. `gguf_sizes.py` reads `<arch>.loop.{start,end,count}` and prints pass-weighted `dense_gb`/`experts_gb` plus `weights_gb` for the fit check.

**Sanity rule:** if a computed ceiling is *below* a speed you actually measured, the ceiling is wrong, not the measurement. Usually the byte count includes something that is not read per token, or the bandwidth measurement is low (CPU-side fallback, or the machine was hot or busy).

With speculative decoding (k drafts, accepted length `a` tokens per step):

```
verify_bytes ≈ dense + lm_head + expert_bytes × (1 − (1 − top_k/n_experts)^(k+1))   # union of routed experts
draft_bytes  ≈ k × (draft_layer_bytes + draft_lm_head_bytes)                         # prune the draft head!
bytes_per_emitted_token = (verify_bytes + draft_bytes) / a
c1_ceiling = measured_bandwidth / bytes_per_emitted_token
```

For a concurrency of N, dense weights are read once per step for all streams; experts follow the union of all rows' routing; KV is per stream. The aggregate ceiling therefore grows almost linearly with N until the expert union and per-stream KV dominate the bytes. This matters on large-memory Macs that serve several users.

## SSD-streaming decode (model larger than the GPU budget)

```
decode ≤ 1 / (bytes_resident_per_token / mem_bw + bytes_missed_per_token / ssd_bw)
```

- `bytes_missed_per_token` is roughly the active expert bytes not in the engine's cache: `active_expert_bytes × (1 − expert_cache_hit)`.
- `ceiling.py` keys: `ssd_gbs`, `resident_gb`, `gpu_budget_gb`, `expert_cache_hit`.
- Measure `ssd_gbs` with `hwmeasure.py --ssd-file` on a large file that is not in the page cache. Internal SSD read speed differs between machines (smaller SSDs are typically slower), so never copy another Mac's figure.
- Record SSD bytes read per run and **SSD read ÷ file size**. The ledger has two counters, and they differ a lot for streamed models:
  - `ssd_read_gb`, `ssd_read_x_file`: the server process's disk reads (`ri_diskio_bytesread`).
  - `disk_read_sys_gb`: physical bytes read by every block device over the run (IOBlockStorageDriver `Bytes (Read)`). Run on an otherwise idle machine and the two should agree; if the machine figure is much larger, something else was reading.
  - Expect large numbers when the experts do not fit. PolyStrata on a 22.7 GB MoE (M4 Air 16 GB, 2026-11-21) read about 280 GB, 12× the file, in a ~6-minute run, and both counters agreed (279.8 vs 281.2 GB). That is about 0.85 GB/s, near half the measured SSD speed: the page cache held almost none of the experts, so decode was SSD-bound.

## SSD-streaming prefill

Engines that stream experts may re-read most of the experts for every prefill chunk:

```
prefill ≤ prefill_chunk_tokens × ssd_bw / file_bytes      (unless compute-bound first)
```

- `ceiling.py` keys: `prefill_chunk_tokens`, `file_gb`, `ssd_gbs`. It prints this beside the compute ceiling; the lower one wins.
- Bigger chunks mean fewer re-reads, but higher peak memory.
- Data point, M4 Air 16 GB, Mference `[prior, n=3]`: SSD read was 1.0× / 3.7× / 16.7× the 19.5 GB file at 1K / 8K / 32K prompts. Doubling the chunk halved the reads but not the time, so that engine was compute-bound at that point.

## Prefill (compute bound)

```
flops_per_token ≈ 2 × active_linear_params
                + 4 × n_full_attn_layers × n_heads × head_dim × position   (causal: average position = L/2)
                + linear-attention / SSM terms
prefill_ceiling(L) ≈ 0.5 × measured_peak_flops / mean_flops_per_token(L)
```

Expect hundreds of tok/s on base chips, not thousands: 106–231 tok/s across 9B dense and 30B-A3B MoE on the M4 Air 16 GB `[prior, n=3]`. Prefill should scale roughly with GPU core count and clocks `[expected, not measured]`. For MoE, small per-expert row counts at a given chunk size lower GEMM efficiency.

Long prompts on small machines are prefill-dominated: a 64K prompt took about 21 minutes on the best engine found for a streamed 35B on the M4 Air 16 GB `[prior, n=3]`. That is why prefix caching comes first for agents (`levers.md`).

## TTFT, startup, KV

- **Short-prompt TTFT floor:** one forward pass (bytes ÷ bandwidth) plus tokenize and schedule.
- **Warm follow-up TTFT:** with a prefix cache, only the new tokens are prefilled. Track it as its own metric (`warm_ttft_s`).
- **Startup floor:** weight bytes ÷ SSD or page-cache speed, plus allocation.
- **KV:** `bytes/token = n_kv_layers × 2 × n_kv_heads × head_dim × bytes_per_elem` (+ the draft layer's own KV). Then `max_full_length_streams = (gpu_budget − weights − state − runtime) / (bytes/token × context)`. `ceiling.py` uses the config's largest context for this line.
- Hybrid Qwen3.5/3.6 models have KV in only 10 of 40 layers (2 KV heads × 256 dim): q8_0 KV is 0.71 GB at 64K and 1.43 GB at 128K. On small-memory Macs KV is rarely the limit; weights and the GPU budget are. On large-memory Macs KV × streams becomes the limit, so size the pool deliberately.

## Worked example A: base chip (M4 Air 16 GB)

**Dense 9B that fits** (`examples/ceiling-qwen35-9b-m4.json`). Qwen3.5-9B MLX 4-bit, about 6 GB on disk.

- Bytes per token are the transformer layers plus the LM head plus KV/state, **not** the file size: the input embedding table (and any vision component) is excluded.
- Bandwidth is the measured value from `hwmeasure.py`, which is below the 120 GB/s spec.
- The resulting ceiling (printed by `ceiling.py` from that file) must land above the best measured result, 20.41 tok/s on oMLX `[prior, n=3]`. If yours does not, apply the sanity rule above.
- Conclusion: this model decodes close to its bandwidth ceiling on that chip. Only fewer bytes (a smaller quant) or speculative decoding can move decode; engine choice moved it from 16.80 (llama.cpp, GGUF) to 20.41 (oMLX) `[prior, n=3]`.

**MoE 35B-A3B that does not fit** (`examples/ceiling-qwen36-35b-a3b-m4-ssd.json`). A 4-bit file is about 20–23 GB against a ~10–11 GB GPU budget, so the regime is "needs streaming".

- The decode ceiling comes from the SSD-streaming formula: the resident part is read from memory, the missed experts from the SSD.
- At long context the prefill ceiling of a chunk-re-reading engine is set by the SSD, not the GPU.
- Measured `[prior, n=3]`: 15.8–16.4 tok/s decode on Mference at 4-bit, 8.39 on PolyStrata at 4-bit (13.29 with its draft), and 45.7 on Kapitsa at 2-bit (10.76 GB, nearly resident). Fewer bytes changed the regime, and with it the ceiling.

## Worked example B: Max-class chip (spec, not measured)

`examples/ceiling-max-class-spec.json` uses **spec** bandwidth for a Max-class chip with a large memory, marked "spec, not measured".

- The same 35B-A3B MoE at 4-bit now **fits** in the GPU budget with room left over, so the SSD terms vanish and the classic decode ceiling applies.
- With several times the bandwidth of a base chip, the single-stream ceiling is several times higher, and the leftover memory can hold KV for several full-length streams.
- The bottleneck moves to per-stream KV, concurrency and the efficiency of the kernels, and speculative decoding has more bandwidth to spend on drafts. All of this is `[expected, not measured]` until someone runs the skill on such a machine and contributes a ledger.

`scripts/ceiling.py` does all of this arithmetic from a small JSON of component sizes plus the `hwmeasure.py` output.
