# inference-optimisation for Apple Silicon

An agent skill that **hill-climbs the serving speed of a local LLM on an Apple Silicon Mac**. It runs on any M-series chip (M1 to M5; base, Pro, Max, Ultra) with 8 GB to 512 GB of unified memory, laptop or desktop, with or without fans.

You point an agent (Claude Code, or any agent that reads `SKILL.md` skills) at a model. It then:

1. measures the Mac and works out the speed ceiling for that model,
2. picks an engine,
3. changes one thing at a time and benchmarks it against controls,
4. keeps only the changes that hold up under long-context and memory-stability checks.

Every result, including every failure, goes into a log.

---

## Showcase: Inkling 2 Mini on a 16 GB MacBook Air

The skill was given one task: *"run Inkling 2 Mini, find the best config and the engine best suited to its architecture"*, for daily agentic coding. Speed, quality and long context all mattered.

**Machine:** MacBook Air M4 (base, 8-core GPU), 16 GB, fanless, macOS 27.2.1. Measured bandwidth was 99.3 GB/s and bf16 matmul 2.72 TFLOPS.
**Model:** Inkling 2 Mini is a 26B-parameter MoE with 128 experts and top-8 routing. It is *looped*: blocks 6–17 run three times, so each token makes 48 layer passes over 24 blocks.

### Before → after

| Metric | Before (starting point) | After: g13 v0.3.6, tuned hybrid quant | Change |
|---|---|---|---|
| Decode, 1 user | 7.3–8.5 tok/s (llama.cpp master, IQ3_S) | **27.8 tok/s** | **~3.4×** |
| Prefill | 120 tok/s (llama.cpp, pp512) | **165 tok/s** at 1K–8K, 139 at 40K | +38% |
| Next agent turn on an 8K conversation | 64–72 s (cold prefill, no cache hit) | **2.0–2.1 s** (prefix cache hit) | **~32×** |
| Usable context | first g13 config killed by the OS (jetsam) during an 8K prefill | **48K**: needle 3/3 at 40K, follow-up and cache soak pass | stable |
| Peak memory | 13.4 GiB on a 24K follow-up, killed (g13, 3-bit) | **11.96 GiB**, no swap or pressure flags | −1.4 GiB |
| Task accuracy (84 checkable items) | 83/84 (q3 baseline) | 83/84 | equal |

The theoretical decode ceiling for this model on this Mac is 33.0 tok/s for the IQ3_S file and 37.6 tok/s for g13's 3-bit layout. Both are bytes read per token divided by measured bandwidth. The final 27.8 tok/s is 74% of the 3-bit ceiling, and the hybrid's smaller experts lift its own ceiling a little higher still.

### How the climb went

| Step | Change | Decode (tok/s) | Result |
|---|---|---|---|
| 0 | llama.cpp master (the only GGUF engine with `inkling2_loop`), IQ3_S, fp16 KV | 7.3–8.5 | baseline, at 24% of its ceiling |
| 1 | q8_0 KV cache | 8.2 | kept |
| 2 | DSpark speculative draft | 11.7 code / 9.6 prose | helps code, hurts prose, needs a 14 GB wired limit |
| 3 | **Engine switch to g13** (Inkling-specific MLX engine), 3-bit experts | 22.4–23.5 | **~2.8×, the biggest single move** |
| 4 | g13 MTP draft | 16–17 | rejected: slower on 16 GB |
| 5 | `--prefill-step` 2048 → 512 | – | fixed the OOM kill during 8K prefill |
| 6 | g13 0.3.1 → 0.3.6, MLX buffer pool 1 GiB → 128 MiB, no mid-prefill SSD checkpoints, L2 SSD prompt cache | 24.0–26.1 | agent turn 64 s → 2.0 s; 8K cache soak passes |
| 7 | Hand-written fused 3-bit MoE kernel | – | rejected: bit-exact but slower than MLX stock |
| 8 | Hybrid quant: 4-bit attention/embeddings/lm_head + 2.5-bit experts | **27.8** | passes every stability gate up to 48K |

Rejected along the way: PolyStrata (1.5–2.4 tok/s), prefill steps of 2048, 1024 and 256, 64K context on 16 GB, and the fused kernel above. All are logged with reasons.

### Honest trade-offs

- The hybrid quant scores the same on tasks (83/84) but has **+4.2% perplexity** against the 3-bit baseline. The skill files that as a tier-2, output-changing trade and leaves the call to the user. The 3-bit config (24–26 tok/s, 32K context) is the lossless fallback.
- The final config uses two small environment-variable patches to g13 (`G13_MLX_CACHE_LIMIT_MB`, `G13_L2_CHECKPOINT_STRIDE`) and a hybrid checkpoint converted locally from public weights. Neither ships in this repo.
- The numbers come from one fanless machine. The GPU sat at about 100 °C under load, so treat them as priors for an M4 base with 16 GB, not promises for your Mac.

### Final launch command

```bash
sudo sysctl iogpu.wired_limit_mb=14336
export G13_MLX_CACHE_LIMIT_MB=128
export G13_L2_CHECKPOINT_STRIDE=0
g13 serve --model ~/.cache/g13/models/oq25e-a4 \
  --ctx 49152 --kv q8 --no-vision --mtp off --idle-ttl 0 \
  --prefill-step 512 --ram-cache 0.25 --disk-cache 4 \
  --host 127.0.0.1 --port 11434
```

The server needs about 13 GiB free, so close browsers and heavy apps first and use a still wallpaper rather than an animated Aerial one. Afterwards, run `sudo sysctl iogpu.wired_limit_mb=0` to restore the default.

---

## What the skill covers

- single-user and concurrent decode
- speculative decoding
- prefill, cold and warm (prefix cache)
- KV cache size and long-context stability
- startup time and time to first token
- models larger than RAM, streamed from the SSD

It works inside the Metal GPU memory budget and watches swap and memory pressure rather than waiting for an OOM. It waits out thermal throttling between runs, and every result has to survive a full-context stability check.

Nothing is tuned to one Mac. The skill profiles the machine first (chip, GPU cores, RAM, wired limit, bandwidth, compute, SSD speed, fans, power state), derives its thresholds from that profile, and orders its levers by regime:

- **Fit:** does the model fit in the GPU budget, fit only with a higher wired limit, or need SSD streaming?
- **Balance:** is the chip bandwidth-poor (base chips) or bandwidth-rich (Max, Ultra)?

## How it works

```
  macprobe.py inventory ─┐   ┌──────────────────────────────────────────────────────────────────┐
  hwmeasure.py ──────────┴─▶ │ THEORY.md: regime (fits / wired limit / SSD streaming),           │
                             │ bytes read per token ÷ bandwidth, SSD ceilings, FLOPs ÷ 50% peak  │
                             └──────────────────────────────────────────────────────────────────┘
                                                      │
 engine choice ─▶ baseline ─▶ where does time go? (decode_profile, routing_trace) ─▶ research
                    ▲                ─▶ own hypotheses (discovery.md) ─▶ prior art ─▶ card ─▶ configs/NEW.json
                    ▲                                                                │
                    │                         queue.sh ctl NEW ctl (lock, caffeinate, AC + no Low Power,
                    │                         cooldown gate, swap/pressure/footprint/disk watchdog,
                    │                         wired limit read back, ≥6 samples, medians)
                    │                                                                │
   PLAN.md + ledger.jsonl ◀── accept only if it beats BOTH neighbouring controls ────┘
          │                    regresses nothing by >3%, and passes its tier's quality gate
          ▼
  long-context needle gate ─▶ concurrent full-KV soak ─▶ plateau? ─▶ pinned clean build
                                                                     ─▶ acceptance gates ─▶ publish
```

### Repository layout

```
skills/inference-optimisation/
├── SKILL.md            the procedure the agent follows
├── references/         loaded only when needed
├── scripts/            the measurement harness
└── examples/           ceiling specs and server configs
PROMPT.md               a paste-in task prompt for agents without skill support
```

**[`SKILL.md`](skills/inference-optimisation/SKILL.md)** covers what is different on a Mac, the machine profile and regime, ceilings, the ground rules, and an open-ended loop: profile where the time goes, research, form your own hypotheses, and test each one with the gate for its risk tier. It ends with when to stop, how to qualify and publish, and how to report.

**[`references/`](skills/inference-optimisation/references)**

| File | Contents |
|---|---|
| [`discovery.md`](skills/inference-optimisation/references/discovery.md) | Where time per token goes, instruments, directions to think in, hypothesis cards, safety tiers, research protocol |
| [`engines.md`](skills/inference-optimisation/references/engines.md) | Which engine for which regime, with dated, versioned evidence |
| [`ceilings.md`](skills/inference-optimisation/references/ceilings.md) | Decode, prefill, KV and SSD-streaming ceilings, the GPU budget, worked examples |
| [`methodology.md`](skills/inference-optimisation/references/methodology.md) | Counting, noise, thermal drift and the cooldown gate, power state, macOS memory accounting |
| [`levers.md`](skills/inference-optimisation/references/levers.md) | Levers tried so far by regime, each tagged with its evidence strength |
| [`gotchas.md`](skills/inference-optimisation/references/gotchas.md) | Metal OOM, swap creep, footprint vs RSS, wired-limit read-back, engine traps, thermals |
| [`publishing.md`](skills/inference-optimisation/references/publishing.md) | Pins, clean builds, the six acceptance gates, stating the qualified machine |

**[`scripts/`](skills/inference-optimisation/scripts)** use only the Python standard library (the system Python 3.9 works) plus `/bin/bash` 3.2. Optional tools degrade with a flag, never a crash: `macmon` (temperatures, GPU activity), MLX (GPU bandwidth and FLOPs), and `sudo -n` (wired limit).

| Script | Purpose |
|---|---|
| `macprobe.py` | `inventory` (machine profile), `mem PID` (physical footprint including Metal allocations), `sample` (one JSON line of system state) |
| `hwmeasure.py` | Measured memory bandwidth, matmul throughput and cold SSD read speed |
| `ceiling.py` | Decode, prefill, KV and SSD-streaming ceilings, plus the "fits?" regime |
| `gguf_sizes.py` | Per-token bytes from a GGUF, pass-weighted for looped models |
| `bench.py` | Full benchmark run: startup, TTFT, decode, concurrency, cold and warm prefill, cache soak, decode at depth, needles, written to `ledger.jsonl` with the machine state |
| `decode_profile.py` | Splits one decode into memory, SSD and other time |
| `routing_trace.py` | MoE expert routing capture and cache-hit simulation |
| `quality.py` | Quality gate: same-output (tier 1) and accuracy-drop (tier 2) checks |
| `queue.sh` | Serialized run queue with a real lock, under `caffeinate`, for control / candidate / control interleaving |

## Install

For Claude Code, at user level, from a clone of this repository:

```bash
git clone https://github.com/Haseebasif7/inference-optimisation-skill.git
cd inference-optimisation-skill
mkdir -p ~/.claude/skills
cp -r skills/inference-optimisation ~/.claude/skills/
brew install macmon
```

`macmon` is optional and adds temperatures and GPU activity without sudo. For GPU-side bandwidth and FLOPs, install MLX in a venv (`python3 -m venv .venv && .venv/bin/pip install mlx`) and run `hwmeasure.py` with that Python.

Then ask, for example:

- *"Find the best engine and config for Inkling 2 Mini on this Mac."*
- *"Hill-climb decode and warm TTFT for the llama-server on :8091 without swapping."*
- *"What's the theoretical max tok/s for this model on this Mac, and will it fit?"*

Other agents can read `skills/inference-optimisation/SKILL.md` directly, or take [`PROMPT.md`](PROMPT.md) pasted in as the task.

## Quick start without an agent

```bash
S=skills/inference-optimisation
python3 $S/scripts/macprobe.py inventory
python3 $S/scripts/hwmeasure.py --json > hw.json
python3 $S/scripts/ceiling.py $S/examples/ceiling-inkling2-mini-m4.json --hw hw.json
mkdir -p configs && cp $S/examples/config-llamacpp-metal.json configs/base.json
python3 $S/scripts/bench.py run configs/base.json
nohup bash $S/scripts/queue.sh base cand base > queue.log 2>&1 & disown
python3 $S/scripts/bench.py show
```

In order, these commands: profile the machine, measure bandwidth and FLOPs, compute ceilings and the regime, set up a config (edit its model path, port and limits), make one benchmark run, run an interleaved A/B in the background, and print the ledger table.

More configs live in [`examples/`](skills/inference-optimisation/examples): oMLX, mlx-lm, Kapitsa, an already-running server, and a Max-class ceiling spec.

## Principles that carried the most weight

- **Understand, then invent.** The levers in the skill are prior art, not a menu. Split the time per token, attack the biggest part, and let the quality gate decide what is safe.
- **Ceilings first.** Without the maximum, you can't tell whether 20 tok/s is great or bad. Count the bytes actually read per token and divide by measured bandwidth.
- **Engine before flags.** On the Inkling run, switching engine moved decode ~2.8×. No flag came close.
- **Noise is ±5–10%, and heat adds more.** Interleave controls, use medians, and cool down between runs.
- **Measure what matters:** real tokens, not stream chunks; real prompt lengths, from the server's usage stats; real memory, meaning physical footprint, swap growth and pressure, not RSS.
- **Speculative decoding is about per-step cost**, not acceptance rate. Sweep the draft count on each chip.
- **Prove full-context stability** with exact-match needles before calling anything "best".
- **Write down failures.** Most of the value in `PLAN.md` is the list of things that did *not* work.

## Tested on

| Chip | Base | Pro | Max | Ultra |
|---|---|---|---|---|
| M1 | – | – | – | – |
| M2 | – | – | – | – |
| M3 | – | – | – | – |
| M4 | **tested**: 16 GB, 8-core GPU, fanless | – | – | n/a |
| M5 | – | – | – | n/a |

Intel Macs are out of scope. How the lever ranking should shift on bigger chips is written down in `levers.md` and tagged `[expected, not measured]`.

## Contributing

PRs with new levers, gotchas, engines or results are welcome. To contribute a result from your Mac:

1. Install the skill and capture the machine:
   ```bash
   python3 $S/scripts/macprobe.py inventory --json > machine.json
   python3 $S/scripts/hwmeasure.py --json --ssd-file /path/to/model-file > hw.json
   ```
2. Run a baseline and at least one lever as `ctl cand ctl` with `queue.sh`.
3. Open a PR adding `results/<chip>-<ram>/` with `machine.json`, `hw.json`, `ledger.jsonl`, `PLAN.md`, `THEORY.md` and your `configs/`. Remove usernames, hostnames and serial numbers first.
4. Tag every number with its evidence strength (`[measured, n≥6]`, `[prior, n=3]`, `[single A/B, n=1]`) and the machine.

## Credit

This is a Mac-native derivative of [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill). The process, the measurement methodology and the hardware-neutral rules (counting, noise, speculative decoding, plateau, publishing gates) come from that project.

## License

MIT. See [LICENSE](LICENSE).
