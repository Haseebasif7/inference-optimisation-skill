# Prompt: run an inference hill-climb on a Mac with the `inference-optimisation` skill

Paste the block below as the task for a coding agent with shell access on the Apple Silicon Mac that serves the model. Fill in the `<…>` fields first. Delete lines that don't apply.

---

You are optimising the serving speed of a local LLM on this Mac. Use the `inference-optimisation` skill. If your harness doesn't load skills, read `skills/inference-optimisation/SKILL.md` now, and read its `references/` files when the skill points to them. Follow its ground rules exactly.

## Target

- **Model:** `<model name / repo @ revision>`, quantization `<e.g. GGUF Q4_K_M / UD-IQ2_XXS / MLX 4-bit>`, file size `<GB>`
- **Engine:** `<llama.cpp (Metal) / oMLX / mlx-lm / Kapitsa / Mference / PolyStrata / BigMoeOnEdge / "choose one">`, version `<build or version>`
- **Current launch:** `<command with --port, or "the server on http://127.0.0.1:PORT">`
- **Machine:** `<chip and tier, e.g. M4 Pro>`, `<GPU cores>` GPU cores, `<RAM>` GB, SSD `<size>` (`<free>` free), wired limit `<0 / MB>`, `<fanless / fans>`, `<laptop / desktop>`. Get these from `scripts/macprobe.py inventory`.
- **Metrics to maximise, in priority order:** `<e.g. c1 decode tok/s, warm follow-up TTFT, prefill tok/s at 4K/32K, c4 aggregate decode, startup time>`
- **Hard constraints:**
  - memory: `<e.g. stay inside the GPU budget / cap of N GiB footprint>`, and no sustained swap growth;
  - context `<e.g. 65,536 tokens>` that must stay stable;
  - concurrency `<N>` users at full context;
  - quality `<lossless only | labelled lossy trades allowed (e.g. a smaller quant)>`;
  - scope `<settings only | settings and engine patches | anything, including output-changing (tier 2) work>`, and a budget for research and downloads `<time / disk>`.
- **Stretch goal from the user:** `<e.g. "30 tok/s c1">`. Check it against the ceiling and report honestly.

## How to manage the work

1. **Set up and measure.**
   - Set up the experiment directory: `PLAN.md`, `THEORY.md`, `configs/`, `ledger.jsonl`, `best-config.json`.
   - Build the machine profile (`scripts/macprobe.py inventory --json`) and measure real bandwidth, matmul throughput and SSD read speed (`scripts/hwmeasure.py --json --ssd-file MODEL_FILE`).
   - Compute the ceilings with `scripts/ceiling.py model.json --hw hw.json`, name the regime (fits / fits with a higher wired limit / needs SSD streaming), and write them to `THEORY.md`.
   - Choose the engine for that regime (`references/engines.md`) and check its flags with `--help`.
   - Measure the baseline with `scripts/bench.py`.
2. **Loop:**
   - Explain where the time per token goes: `scripts/decode_profile.py`, and `scripts/routing_trace.py` for a MoE model on prompts from my real workload.
   - Generate your own hypotheses across the map in `references/discovery.md`. You are not limited to the levers in the skill: engine patches and techniques you find by research count. Check prior art (`references/levers.md`, `references/engines.md`) after brainstorming, not before.
   - You may search documentation, source, issues and papers when it helps. Treat what you find as a hypothesis until measured here, and treat downloaded code as untrusted.
   - Write a hypothesis card in `PLAN.md` for each idea worth testing (predicted gain, safety tier, kill criterion) and test the best one first.
   - Make exactly one change in a new config.
   - Run it between two controls with `scripts/queue.sh ctl cand ctl`.
   - Accept or reject it, and log the numbers and the reason in `PLAN.md`.
   - Never rerun something `PLAN.md` already rejected without a new reason.
3. **Gate every new best:**
   - long-context needle retrieval at ~50%, then ~100% of the context;
   - a concurrent full-length soak if the KV pool is sized for N users;
   - the quality gate for the change's tier: `scripts/quality.py compare --tier 1` for engine changes that should not change outputs, `--tier 2` plus a perplexity comparison for changes that do.
4. **Safety, always:**
   - one engine and one benchmark at a time (the `queue.sh` lock);
   - AC power, Low Power Mode off (detect and flag it; change it only with my consent, and restore it);
   - the cooldown gate between runs;
   - the swap, pressure, footprint and disk watchdog on;
   - wired limit set only through the harness, read back and restored at exit;
   - an explicit `--port`, bound to localhost;
   - drain requests before stopping a server, never force-kill mid-batch;
   - detach long queues with `nohup … & disown` so they survive restarts (`queue.sh` keeps the Mac awake with `caffeinate`).
5. **Credentials:** if a sudo password or token is needed, ask once, through your harness's secret mechanism. Prefer a sudoers rule for exactly `/usr/sbin/sysctl iogpu.wired_limit_mb=*`. Never print a secret, commit it, or put its path in anything published.
6. **Disk:** check free space before downloading a model. Keep the free-disk floor the harness enforces; delete one model before fetching the next, after asking.
7. **Cadence:** if told "don't stop", keep looping. When three hypotheses in a row land inside noise and a fresh profile shows nothing left within scope, write a STATUS/plateau section in `PLAN.md` and keep going at a slower cadence. Otherwise, hand back at the plateau.
8. **Afterwards:** restore the best server on its usual port, unless the user asked for the GPU to be freed.

## How to report

Every report, whether progress or final, starts with the machine (chip, tier, GPU cores, RAM, macOS, regime) and this table:

| Metric | Baseline | Now | Ceiling | How measured |
|---|---:|---:|---:|---|
| c1 decode | | | | median of N, thinking on/off, prompt panel, temperature |
| cN decode | | | | wall-clock aggregate and per stream |
| Prefill 4K / 32K / long | | | | cold unique prompt, prompt_tokens ÷ TTFT |
| Warm follow-up TTFT | | | | same document, cached_tokens |
| Decode at depth | | | | 256 tokens after a long prompt |
| Time to final answer | | | | thinking runs only |
| KV capacity | | | | tokens, and N × context proven by soak |
| Startup / TTFT | | | | |
| Peak footprint | | | | `macprobe.py mem`, vs cap and GPU budget |
| Swap growth / pressure | | | | since run start; max pressure level |

Then:

- **What got the gains,** one line each, with the measured effect.
- **What limits further gains,** with evidence: percentage of ceiling, SSD read ÷ file size, acceptance by depth, temperature.
- **Known limitations,** e.g. decode drop at depth, throttling on long runs.
- **System state you changed:**
  - wired limit;
  - Low Power Mode;
  - running servers;
  - models downloaded and disk used;
  - uncommitted code;
  - branches that must not be deleted;
  - files to clean up.
- **What you did *not* verify.**

Rules for the report:

- Use medians, not best runs. Label single runs and medians of fewer than 6.
- Never mix numbers from different harnesses or different machines without saying which is which.
- If asked to publish, follow `references/publishing.md`:
  - land the code on a pinned commit;
  - build cleanly from pins;
  - run the acceptance gates;
  - prove the clean build matches the best;
  - state the machine it was qualified on and the smallest it should fit;
  - grep for secrets;
  - open a PR from the current main.

## When the user says "take it down" or "free the GPU"

1. Abort and drain requests.
2. Stop the server.
3. Confirm no model processes remain and the GPU is idle (`gpu_active_ratio` near 0).
4. Stop any loop.
5. Restore the wired limit and any setting you changed (e.g. Low Power Mode), and mention anything still changed.
