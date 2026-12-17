---
name: inference-optimisation
description: >
  Hill-climb the serving speed of a local LLM on any Apple Silicon Mac (M1-M5, base to
  Ultra, 8-512 GB): decode and concurrent tok/s, prefill, warm TTFT, speculative decoding,
  KV cache, memory and full-context stability. Profiles the machine, computes ceilings
  (bandwidth, compute, SSD streaming), picks the engine, splits where time per token goes,
  then generates and tests its own hypotheses (settings, engine patches, techniques found by
  research) with noise-controlled A/B runs, thermal and swap guards, and quality gates
  scaled to risk. Use to optimise, tune, benchmark or hill-climb llama.cpp, MLX, mlx-lm,
  oMLX, Kapitsa, PolyStrata or similar on a Mac, find the max possible tok/s, or publish a
  tuned recipe. Triggers: Apple Silicon, MacBook, Mac Studio, unified memory, Metal, MLX,
  GGUF, wired limit, MoE, expert offloading, SSD streaming, tok/s, TTFT, prefix cache, MTP.
---

# Inference optimisation on Apple Silicon (hill-climbing a model server)

You improve how fast a model server runs on one Mac, with evidence. You are not limited to the settings
listed in this skill: they are prior art. Your job is to understand where the time goes on this machine and
find what shrinks it, including ideas nobody has written down, engine changes, and techniques you find by
research. The skill supplies the physics, the instruments, the safety tiers and the discipline.

The loop is:

1. Profile the machine, measure the baseline, calculate the ceiling and name the regime.
2. Explain where the time per token goes (`decode_profile.py`, plus `routing_trace.py` for MoE).
3. Research the dominant term when useful: current engine docs, recent techniques.
4. Generate hypotheses across the whole map of directions (`references/discovery.md`), *then* check them
   against prior art (`levers.md`, `engines.md`).
5. Write a hypothesis card for each one worth testing: predicted gain, safety tier, kill criterion.
6. Test the best card with controls and the gate for its tier. Keep or reject it, and write down why.
7. Repeat until the remaining gap needs work out of scope, then qualify and publish.

This skill covers every Apple Silicon Mac. Nothing in it is tuned to one machine: thresholds are derived from the machine profile, and ideas come from measuring where the time goes on that machine. Intel Macs are out of scope.

Detailed references, read when needed:

- `references/discovery.md`: where time goes, instruments, the map of directions, hypothesis cards, safety
  tiers, research protocol. Read before generating ideas.
- `references/engines.md`: which engine for this model on this Mac. Read before tuning any flag.
- `references/ceilings.md`: theoretical maxima on Apple Silicon, the GPU budget, SSD-streaming ceilings, worked examples.
- `references/methodology.md`: measurement pitfalls, statistics, thermal drift, macOS memory accounting.
- `references/levers.md`: what has been tried, by regime, with tagged evidence. Prior art, not a menu.
- `references/gotchas.md`: Mac, Metal and engine traps.
- `references/publishing.md`: qualification gates, pinning, results.
- `scripts/`: a standard-library harness (system Python 3.9, `/bin/bash` 3.2):
  - `macprobe.py inventory [--json]`: the machine profile. `macprobe.py mem PID`: physical footprint of the server's process group. `macprobe.py sample`: one JSON line of system state.
  - `hwmeasure.py [--ssd-file PATH] [--json]`: measured bandwidth, matmul throughput, cold SSD read.
  - `gguf_sizes.py MODEL.gguf [--json]`: bytes per tensor category from a GGUF header, for `ceiling.py`.
  - `ceiling.py MODEL.json [--hw HW.json]`: decode, prefill, KV and SSD-streaming ceilings plus the "fits?" regime.
  - `bench.py run CONFIG.json [--long N] [--skip-cN] [--reps N]` and `bench.py show`.
  - `decode_profile.py CONFIG.json [--model-json M.json --hw hw.json]`: one decode on a running server, split
    into memory / SSD / other time, with GPU active ratio, server CPU and SSD MB per token.
  - `routing_trace.py capture-mlx MODEL --prompts FILE` and `routing_trace.py analyze TRACE`: MoE expert
    concentration, reuse between tokens, simulated expert-cache hit rates, hot-set stability.
  - `quality.py make-set | run | compare | ppl-mlx`: the quality gate for tier 1 (same output) and tier 2
    (output-changing) work; `ppl-mlx` measures perplexity offline for mlx-lm models, with an optional patch file.
    Tier-2 verdicts are PASS, FAIL or INCONCLUSIVE (set too small, baseline too weak, or no perplexity).
  - `queue.sh NAME...`: serialized queue of `configs/NAME.json` runs with a real lock, under `caffeinate`.

## What is different on a Mac

1. **Unified memory with a GPU cap.** Metal can only use memory up to the wired limit (`iogpu.wired_limit_mb`; 0 means a macOS default fraction of RAM). It can be raised with sudo, resets on reboot, and must always be read back.
2. **The failure mode is swap, not OOM.** macOS compresses, then swaps to the SSD. Speed collapses quietly. Watch swap growth, memory pressure and free disk.
3. **Metal OOM looks like an HTTP error:** a 500 "Compute error" (llama.cpp) or a dead engine answering 404 (mlx-lm).
4. **Models larger than RAM are normal** for MoE: experts stream from the SSD. That adds SSD-bandwidth ceilings for decode and prefill.
5. **Chips throttle,** fanless ones most. Runs need a cooldown gate, not just interleaving.
6. **Power state moves results:** battery, Low Power Mode.
7. **None of the CUDA/XPU levers exist** (graphs, FP8/INT8 tensor cores, containers with GPU access). Engine choice is the biggest lever instead.

## 0. Before touching anything

- **Write down the targets and constraints** the user gave. Ask only if one is missing and it changes what you do.
  - Metrics that matter: c1 decode, cN decode, prefill at several lengths, cold and warm TTFT, startup, time to final answer if thinking is on.
  - Memory cap, or "stay inside the GPU budget without swap".
  - Context length that must stay stable, and the number of concurrent users.
  - Which quality changes are allowed: lossless only, or labelled lossy trades such as a smaller quant. This
    decides whether tier-2 work (`discovery.md`) is allowed at all.
  - How far you may go: settings only, or engine patches too; and how much time or disk research and
    downloads may use. Default when unstated: settings and engine patches, tier 2 only proposed, not applied.
- **Build the machine profile:** `python3 scripts/macprobe.py inventory --json > machine.json`. It reports chip and tier, P/E cores, GPU cores, RAM, macOS, wired limit and GPU budget (`gpu_budget_source` says whether the budget was read or estimated), swap, pressure, SSD size and free space, fans, AC/battery, Low Power Mode, top memory processes and engine versions.
  - Close or note background memory users (VMs, other model servers) before the baseline.
  - If on battery or in Low Power Mode, tell the user. Low Power Mode is their setting: never change it silently.
- **Measure, don't trust spec sheets:** `python3 scripts/hwmeasure.py --json [--ssd-file MODEL_FILE] > hw.json`. Run it with a Python that has MLX: an MLX engine's own Python works (oMLX via Homebrew ships one at `/opt/homebrew/Cellar/omlx/<version>/libexec/bin/python3.11`), or `pip install mlx` in a venv. Without MLX the numbers are a labelled CPU-side fallback.
- **Name the regime** (`references/ceilings.md`):
  - **Fit:** fits in the GPU budget / fits only with a higher wired limit / needs SSD streaming.
  - **Balance:** bandwidth-poor (base chips) vs bandwidth-rich (Max, Ultra).
- **Choose the engine** for that regime (`references/engines.md`) and check its flags with `--help`.
- **Check the model's trained context** (`max_position_embeddings` or the GGUF `context_length`) against the target context. Beyond it, output quality collapses whatever the speed; say so before benchmarking there.
- **Read any existing experiment log for this machine and model** (`PLAN.md`, `ledger.jsonl`, `patches/` in earlier work directories). Never rerun a rejected experiment without a new reason. Rows from another directory are comparable only if machine, engine build, flags such as ON_BATTERY, and bench settings match; otherwise re-run a control here and cite the old numbers as priors.
- **Create the working directory:**
  - `PLAN.md`: a timestamped log of every experiment, with numbers, verdict and reason.
  - `THEORY.md`: the machine profile summary, regime and ceilings.
  - `ledger.jsonl`: one line per run, from the harness. Every row carries the machine profile.
  - `configs/`: one JSON per run.
  - `best-config.json`.

## 1. Ceilings first

Compute the theoretical maximum for each metric before optimising (`scripts/ceiling.py model.json --hw hw.json`, `references/ceilings.md`):

- **Decode is memory-bandwidth bound.** Count the bytes *read* per emitted token, not the file size:
  - dense weights;
  - active experts: top-k ÷ experts × expert bytes;
  - LM head;
  - KV read at the working context.
  - The input embedding table is not read per token; a vision tower is not read in text decode.
  - Divide by measured bandwidth.
  - Speculative decoding divides the target's bytes by the accepted length and adds the draft's bytes.
  - If a computed ceiling is below a speed you measured, the byte count (or the bandwidth measurement) is wrong.
- **SSD streaming** (model over the GPU budget): `decode ≤ 1 / (resident/mem_bw + missed/ssd_bw)`; streaming prefill ≤ `chunk_tokens × ssd_bw / file_bytes`.
- **Prefill is compute bound.** FLOPs per token ≈ 2 × active params, plus attention. Divide by ~50% of measured peak. Expect hundreds of tok/s on base chips. If you measure faster than this "practical" ceiling, the 50% MFU guess is too low for this engine or the active-parameter count is wrong: recompute with `mfu` from your measurement, and treat the ceiling at MFU 1.0 as the hard limit.
- **TTFT floor:** one forward pass plus tokenize and schedule. Warm TTFT with a prefix cache: only the new tokens.
- **Startup floor:** weight read from SSD or page cache plus allocation.
- **KV and fit:** weights + KV × streams + runtime vs the GPU budget. That gives how many full-length streams fit.

Report progress as a percentage of the practical ceiling. If the user's target is above the ceiling, say so early, with the arithmetic.

## 2. Ground rules (non-negotiable)

1. **One change per experiment.** Give each its own config file. Derive new configs from the current best.
2. **Control for noise.** Run-to-run noise is typically ±5–10%.
   - Take ≥6 decode samples per run and use the median.
   - Run controls on both sides of each candidate: `queue.sh ctl cand ctl`.
   - Accept only if the candidate beats both neighbouring controls on its target metric and regresses nothing by more than ~3%.
   - Repeat any single surprising win.
3. **Keep the environment fixed.**
   - AC power (`require_ac`) and Low Power Mode off. Detect and flag; change Low Power Mode only with the user's consent (`sudo pmset -a lowpowermode 0`) and restore it.
   - The cooldown gate before every run: wait until the GPU is back near its own idle temperature (`macmon`), with a timeout. Record start and peak temperature.
   - Idle host: no other model servers, VMs or downloads.
   - Record the state at the end of each run, and void the run if it changed.
4. **One engine, one job at a time.** `scripts/queue.sh` holds a lock and exits loudly (75) if it is held.
   - Always pass an explicit `--port` and bind to localhost. `bench.py` refuses to launch if something already answers on `base_url`, unless the config has `stop`.
   - Never use `pkill -f`/`pgrep -f` patterns that can match your own shell. Kill by PID.
   - Detach long queues so they survive agent restarts: `nohup bash scripts/queue.sh … > queue.log 2>&1 & disown` (`queue.sh` runs under `caffeinate -dimsu`, so the Mac doesn't sleep). macOS has no `setsid`, `flock` or `timeout`.
5. **Watch memory the macOS way.** The `bench.py` watchdog trips on physical footprint over the cap, swap growth since the run started, sustained critical pressure, or free disk under the floor. Limits come from the config; defaults are derived from the machine profile (see the `bench.py` module docstring). A trip is a result, not an error.
   - `ps` RSS misses Metal allocations; use `macprobe.py mem PID`.
   - If the config sets `wired_limit_mb`, the harness sets it, reads it back, refuses on mismatch, and restores it at exit. Never report a wired limit you didn't read back.
6. **Stability gates.** A config is only "best" after it passes:
   - a long-context retrieval run, with needles in a ~50% then ~100% context document, found exactly;
   - a soak with concurrent full-length requests, if the KV pool is sized for N users (large-memory Macs do this);
   - a prompt-cache growth soak (`bench.py` config `cache_soak`: N distinct long conversations) for any engine with a prefix cache, since an unbounded cache ends in a Metal OOM hours into real use;
   - the quality gate for its tier: `quality.py compare --tier 1` for a change that claims the same output
     (with a second baseline as the noise floor), `--tier 2` plus a perplexity comparison for one that
     changes outputs.
7. **Never force-kill a server mid-batch.** Abort requests, wait for the drain, then stop with a timeout. `bench.py` stops the server it launched at the end of each run.
8. **Verify outputs, not just speed.** Flag looping output, failed requests, Metal OOM (500 "Compute error", or 404 from a dead engine) and an idle GPU. Never score anything from a dead server. A suspiciously fast result is usually broken output.
9. **Log everything in `PLAN.md`,** including failures and why they failed. Negative results are the most reusable output.
10. **Research and outside code.** Searching docs, source, issues and papers is allowed and encouraged
    after diagnosis (`discovery.md` section 6). Treat what you find as a hypothesis until measured here.
    Downloaded code is untrusted: own directory, read build scripts first, pin to a commit, never pipe into a
    shell. Never put the user's personal or project details into a search or post anything.
11. **Secrets:** never ask twice for a credential the user already saved. Never print it, and never copy it or its path into anything published. For the wired limit, prefer a sudoers rule for exactly `/usr/sbin/sysctl iogpu.wired_limit_mb=*` over storing a password.

## 3. The loop

```
profile + baseline + ceiling → where does time go? → research (if useful) → brainstorm across the map
   ↑                                                                                   ↓
   │                                     check prior art (levers.md, engines.md) → hypothesis cards
   │                                                                                   ↓
   └── update best-config + PLAN.md + ledger ← accept / reject ← ctl/cand/ctl + gate for the card's tier
```

### Generating ideas

Read `references/discovery.md` once per task. Then, for the current best config:

1. **Split the time.** Run `decode_profile.py` (and the prefill and depth phases of `bench.py`). For a MoE
   model, capture a routing trace on prompts from the real workload. Name the dominant term with numbers.
   Check whether any of the time sits on a path that shouldn't exist (an op on the CPU, a feature compiled
   out for macOS): engine code and kernels are levers too, in any engine (`levers.md`).
2. **Brainstorm before reading the lever list.** For the dominant term, go through every direction in the
   map (compute less, move less, move earlier, overlap, reuse, guess and verify, change the workload,
   change the system) and write down what each would mean here. Settings, engine patches and new
   techniques all count.
3. **Research** where your own knowledge runs out: the engine's current flags and internals, and recent
   work on the dominant term.
4. **Then check prior art.** `levers.md` and `engines.md` say what was already measured, and what failed and
   why. Drop ideas already rejected for the same reason; keep ones whose reason no longer holds.
5. **Write cards and rank them** by predicted gain × probability ÷ cost. Kill expensive ideas cheaply first:
   a trace simulation or ceiling calculation before a patch.

Cheap, known wins usually come first in practice: the right engine for the regime, and a prefix cache for
agent loops (`levers.md`, "Always first"). Do them early, but don't stop there.

### When a lever fails

- **If a lever gives nothing on a small-memory Mac,** check swap growth and pressure in the ledger before concluding: a lever that pushes the machine into swap can hide its own gain.
- **If higher acceptance doesn't give higher tok/s,** the draft costs too much. Measure per-step time.
- **If a weird result appears,** suspect the measurement first: tokens counted per streamed chunk, prompt length not measured with the real tokenizer, cache hits, thermal state, Low Power Mode, battery, swap, or a server that died and is answering errors.

### Plateau

Declare a plateau when three consecutive cards land inside noise *and* a fresh profile shows the dominant
term is either near its ceiling or needs work outside what the user allowed. Write a STATUS section in
`PLAN.md` with:

- best numbers vs baseline vs ceiling;
- the time split now, and what limits further gains, with evidence;
- open cards ranked by predicted gain and cost, including tier-2 ideas the user could allow.

Then keep the loop alive at a slower cadence if the user said "don't stop", or hand back.

## Where the priors come from

The measured evidence in `references/` comes from **one machine**: a MacBook Air M4 (base, 8-core GPU), 16 GB, fanless, macOS 26.3, Nov 2026, mostly medians of 3 (`[prior, n=3]`). No Pro, Max or Ultra chip, no M1–M3 or M5 machine, and no Mac with more than 16 GB has been measured. Advice for those classes is reasoning, marked `[expected, not measured]`. Trust your own ledger over these priors, and contribute it back (see the README).

## 4. Qualify and publish

See `references/publishing.md`.

- Pin the engine by Homebrew version or build number and source commit (plus patch diffs), weights by revision and SHA-256, and record macOS, chip, GPU cores, RAM and the read-back wired limit. Build from those pins in a clean checkout, never from a dirty tree.
- Run the acceptance gates on the clean build: load, chat, reasoning, tools round-trip, a long-context needle, and speed.
- Then A/B the clean build against your best to prove they match.
- State the machine it was qualified on and the smallest machine it is expected to fit.
- Report which numbers come from which harness. Gate numbers (e.g. thinking on, first 30 s) and hill-climb numbers (thinking off, medians) are not comparable.

## 5. Reporting to the user

- **Start with a table:** metric, baseline, now, ceiling, how it was measured (median of N, cold or warm, which harness). Include warm TTFT, swap growth and peak footprint.
- **Name the machine** (chip, tier, GPU cores, RAM, macOS) and the regime.
- **Then:** what got the gains (with the card and its tier, and quality numbers for tier 1/2), why it stops here, the known limitations, and the system state you changed (wired limit, Low Power Mode, running servers, downloaded models and disk used, uncommitted code, branches that must not be deleted).
- **Say plainly** what was not verified.
- **When asked to free the GPU:** drain, stop the server, restore the wired limit and any setting you changed, confirm no model processes remain and the GPU is idle (`gpu_active_ratio` near 0 in `macprobe.py sample`), and end any loop.
