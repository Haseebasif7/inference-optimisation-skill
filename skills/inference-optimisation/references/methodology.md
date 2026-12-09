# Measurement methodology

Most "wins" and "regressions" in inference tuning are measurement errors. In every case below, a check like this changed a conclusion.

## Counting

- **Count tokens with the tokenizer or the server's usage stats, not streamed chunks.** With speculative decoding, engines emit several tokens per SSE chunk; counting chunks under-reports decode. Use `stream_options: {include_usage: true}`, or re-tokenize the output. Some Mac engines omit `usage` in the stream: `bench.py` then retries non-streaming and flags `NO_USAGE` rather than storing a silent `None`.
- **Size prompts with the real tokenizer.** "Random word" documents were ~3.5 tokens per word, not ~1.3–1.9, so nominal "32K/128K" cells were really 58K/232K. Chat templates add tokens too. `bench.py` calibrates tokens per word against the server's `prompt_tokens` and checks every length against the configured context (`CTX_OVERFLOW` if it would not fit).
- **Build prompts before the clock starts.** Make them unique per run, with a random prefix, so prefix caching cannot hit, unless you are measuring cache hits deliberately.
- **Decode tok/s:** completion tokens after the first token ÷ time since the first token.
- **Prefill tok/s:** prompt tokens ÷ TTFT on a cold, unique prompt. Report cold and warm (cache-hit) separately; never publish a cache-hit prefill as prefill.
- **Concurrent throughput (cN):** total completion tokens across N streams ÷ wall time from first start to last finish. Per-stream sums overstate it when streams don't overlap. Verify the server actually ran N at once (slots, state slots).
- **Engines without `ignore_eos`** stop when the model decides. Use a long-generation prompt and real `completion_tokens`.

## Noise

- Expect ±5–10% run-to-run. Sources include:
  - thermals and clocks (large on fanless Macs, see below);
  - power source and Low Power Mode;
  - background CPU and memory load (VMs, indexing, downloads);
  - prompt content, because acceptance depends on text type.
- Take ≥6 decode samples and use the median. Use a fixed, seeded prompt panel; random prompts moved acceptance from 2.4 to 3.7 in one upstream study and made c1 comparisons pure noise.
- **Interleave runs:** control, candidate, control. Compare a candidate only with its neighbours. Drift over an hour can exceed the effect you are measuring: the same config measured 53.8 and then 49.5 an hour apart (upstream).
- **When comparing engines,** run them on the same machine on the same day, back to back. Accept "B is faster" only if a bootstrap 95% CI of median(B)/median(A) is above 1.0.
- Discard cold first runs and the first boot after a cache miss (page cache, kernel compilation, model conversion).
- **Also distrust a warm first run.** Right after a model file is downloaded or copied, much of it is still in the page cache, so a model that streams from the SSD runs faster than it will later. PolyStrata on a 22.7 GB MoE (M4 Air 16 GB, 2026-11-21): 11.29 tok/s just after the download, 9.59 on the next run. Make the first control a throwaway, or set `purge_before: true` in the `bench.py` config. That runs `sudo -n /usr/sbin/purge` before each launch, so every arm starts with the same empty page cache, and it needs a sudoers rule for `/usr/sbin/purge`.
- Microbenchmarks need interleaved min-of-N timing; clock ramp-up can make a kernel look several times slower than it is.
- **Label strength honestly.** A median of 3 is a prior (`[prior, n=3]`); a single A/B inside the ±5–10% band is `[single A/B, inside noise]`, however tempting the sign. A single A/B outside the band, never repeated around a control, is `[single A/B, n=1]`: a lead to re-test, not an accepted lever.

## Thermal drift and the cooldown gate

- Apple Silicon throttles under sustained load, most on fanless machines. On a MacBook Air M4 16 GB (Nov 2026) the GPU sat at about 102 °C on every sustained run, and decode fell 13.1 → 11.5 tok/s over 10 min on a 9B `[prior, n=3]`. A candidate run right after a hot control looks worse than it is.
- **Cooldown rule:** before each run, wait until the GPU temperature is back near the machine's *own* idle baseline, with a timeout. `bench.py` does this with `macmon` (`temp.gpu_temp_avg`, `temp.cpu_temp_avg`); the delta and timeout are config keys (`cooldown`), with defaults documented in the `bench.py` module docstring.
- Without `macmon`, it sleeps a fixed time and flags `NO_TEMP`. If the timeout is hit, it flags `COOLDOWN_TIMEOUT`; treat such runs as suspect when they decide a verdict.
- Record `gpu_temp_start_c` and `gpu_temp_max_c` in every row, and compare them between the control and candidate.
- On the M4 Air 16 GB, cooling back to idle took 3–15 min `[prior, n=3]`. Machines with fans should be much quicker `[expected, not measured]`, but keep the gate.

## Power state

- Run on AC power with Low Power Mode off. `bench.py` refuses on battery when `require_ac` is set and refuses in Low Power Mode unless `allow_low_power` is set, flagging `ON_BATTERY` / `LOW_POWER`.
- Low Power Mode is the user's setting. Detect and flag it; change it (`sudo pmset -a lowpowermode 0`) only with consent, and restore it afterwards.
- Record the state at the end of each run too, and void the run if it changed.

## Speculative decoding specifics

- Judge per-step time (ms per verify step) and accepted length separately. tok/s = a ÷ step_time.
- Higher acceptance can be slower: a 7-token draft accepted 3.26 vs MTP's 2.85, yet ran 11–14% slower (upstream).
- Acceptance counters may only update on request completion, so a short window sees a biased sample. Probe whole requests.
- Acceptance depends on content and temperature. Code and greedy decoding draft far better than sampled prose. Report the panel, temperature and thinking mode with every number.
- A greedy equivalence check (spec on vs off) can diverge because of numerics: different kernels for 1 vs k rows. Compare logits at the divergence point before calling it a bug. A top-2 tie of 0.016 nats is not a bug.
- Bandwidth-poor chips pay more per extra draft. Sweep the draft count on each machine instead of copying another machine's best.

## Long context

- A fixed decode window can end inside a long prefill. Use a dedicated long-context run: a cold request, then a warm same-document request (`cold_ttft_s`, `warm_ttft_s`, `cached_tokens`).
- **Decode at depth** is its own metric (`depth_<L>_decode`): on a Mac decode falls sharply with depth. PolyStrata on the M4 Air 16 GB: 8.39 → 4.77 → 3.35 tok/s at short / 32K / 64K `[prior, n=3]`.
- Retrieval needles (3 random codes at different depths, answered exactly) prove the whole context works. Speed alone doesn't.
- **Turn thinking off for the needle check** (`extra_body: {"chat_template_kwargs": {"enable_thinking": false}}`). With thinking on, a reasoning model spends the whole answer budget thinking and never writes the codes, so a working context scores 0/3. Seen with Qwen3.5 on llama.cpp, 2026-11-21.
- **One cold prefill per long check.** A cold 64K prompt can take 20+ minutes on a base chip, so `bench.py run … --long N` reuses it: the cold request gives prefill and retrieval, and a warm follow-up on the same document gives warm TTFT, `cached_tokens` and decode at depth. Turn the separate phases off for that run (`prefill_lengths: []`, `depth_lengths: []`, `warm_followup_length: 0`).
- Prefill lengths default to a spread up to the configured context. A length whose estimated time (from the measured prefill rate) exceeds the time budget is skipped and flagged `PREFILL_SKIPPED`, so say so in the report rather than implying it was measured.
- For thinking runs, report **time to final answer** (`final_answer_s`), not just decode tok/s.

## Output sanity

- Flag looping output (repeated shingles), failed requests, an idle GPU, prefill inside the decode window, and KV-bound admission. A 117 tok/s "record" (upstream) was a model emitting a numbered list in a loop.
- **Idle-GPU check:** with `macmon`, `gpu_active_ratio` during the decode window should be high. A low value means the work is on the CPU (offload, a fallback path) or the server is waiting on something else.
- Never score quality from a dead server: an engine that died on Metal OOM can answer 404 to every later request.

## Memory on macOS

- **Physical footprint, not RSS.** Metal allocations are in the process footprint and missing from `ps` RSS. `scripts/macprobe.py mem PID` returns the footprint in bytes, summed over the server's process group.
- **System-level for streamed models.** mmap'd weights are clean, file-backed pages outside the footprint. `scripts/macprobe.py sample` gives one JSON line with memory, swap, pressure, wired limit, free disk and (with `macmon`) temperature and GPU activity.
- **Swap growth from the run start,** not absolute swap: macOS may already hold gigabytes of swap at idle.
- **Pressure:** `kern.memorystatus_vm_pressure_level` (1 normal, 2 warn, 4 critical). Sustained critical pressure means the run is measuring the SSD, not the engine.
- **Watchdog:** `bench.py` samples every few seconds and trips on footprint over the cap, swap growth over the limit, pressure critical for too long, or free disk under the floor. The limits come from the config (`memory`), with defaults derived from the machine profile and documented in the `bench.py` module docstring. A trip stops the run and is recorded as a result (`MEM_CAP`, `SWAP_GROWTH`, `PRESSURE`, `DISK_LOW`).
- Record `mem_peak_gib`, `swap_growth_gb`, `pressure_max` and `wired_mb` in every row.
- **Memory gate:** on a machine that also runs other work, set `min_avail_gib` (somewhat below what a quiet machine shows at launch). Every arm then starts with comparable free memory, and `avail_mem_gib_launch` in each row shows it did.

## Profiling

- Profile by stage (matmul, attention, MoE, linear attention, sampling) before picking the next lever. If the dominant part is already near its ceiling, move on.
- Debug builds that remove work change code generation, so they are not valid lower bounds.
- Look at engine logs for silent fallbacks (CPU paths, disabled caches) before profiling kernels.
