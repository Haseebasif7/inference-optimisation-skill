# Finding your own improvements

The rest of `references/` records what has been tried. This file is about finding what hasn't. It gives you a
model of where time goes, instruments to see it, a map of directions to think in, a research protocol, and the
safety tiers that decide how much proof a change needs. It does not tell you what to do. The best idea for
this model, engine and Mac may be one nobody has written down.

## 1. Where the time goes

Every token's time is a sum (with overlap) of a few terms. An idea is only worth building if it shrinks the
term that dominates *on this run*.

**Decode, per token:**

- **Memory reads:** bytes read per token ÷ memory bandwidth. Bytes = dense weights + active experts + LM head
  + KV at the current depth (`ceiling.py`). On a Mac this is usually the floor.
- **SSD reads:** bytes missed in memory ÷ SSD bandwidth, when weights stream. Can be 10–50× slower per byte
  than memory, so a small miss rate dominates.
- **Compute:** FLOPs ÷ achieved throughput. Small at c1 decode unless dequantisation or attention at depth is
  expensive.
- **CPU work:** offloaded layers, sampling, tokenisation, Python or scheduler overhead.
- **Waiting:** syncs between CPU and GPU, many small kernel launches, serialized I/O, locks. Shows up as an
  idle GPU with nothing else busy.

**Prefill:** compute-bound in principle; on streaming engines, bounded by how often each chunk re-reads
weights from the SSD. **TTFT:** prefill of the uncached part plus scheduling. **Concurrency:** the same terms,
with weight reads shared across streams and KV reads not.

Write the split down for the current best config before generating ideas. If the measured speed is above
the ceiling you computed, your model of the system is wrong: fix it first.

## 2. Instruments

Observe before you guess. The harness gives:

| Question | Tool |
|---|---|
| What is the theoretical limit, and is the model fitting or streaming? | `ceiling.py`, `hwmeasure.py`, `gguf_sizes.py` |
| Which term dominates decode right now? | `decode_profile.py CONFIG --model-json M --hw HW` (memory / SSD / other split, GPU active, server CPU, SSD MB per token) |
| For a MoE: which experts fire, how concentrated, how much do they repeat, what would a cache hit? | `routing_trace.py capture-mlx` then `analyze` (or write the same trace format from another engine). Most useful when experts stream or a cache is being sized; when the model fits, it mainly costs out speculative or expert-skipping ideas. |
| Does the follow-up turn reuse the previous answer, and does the prompt cache stay bounded? | `bench.py` warm phase (`turn2_uncached_tokens`) and `cache_soak` |
| Speed, memory, swap, thermal per config | `bench.py run`, `bench.py show` |
| Did quality survive? | `quality.py run` / `compare`, and `quality.py ppl-mlx` (or `llama-perplexity`) for tier 2 |

macOS tools that need no extra install:

- `sample PID 5`: CPU call stacks of the server, to find what the CPU is doing.
- `macprobe.py sample`, `macmon pipe`: GPU active ratio, power, temperature.
- `vm_stat 1`, `iostat -d 1`: paging and disk throughput while a request runs.
- `xctrace record --template 'Metal System Trace' --attach PID`: per-kernel GPU timeline (needs Xcode).
- MLX: `mx.metal.start_capture(path)` for a Metal capture of one step. llama.cpp: the `timings` block in each
  response, `--verbose`, and `GGML_METAL_*` debug environment variables (check the source of your build).

Look for silent fallbacks while you observe: graph splits or "unsupported op" lines in the engine log, a
busy server CPU during decode, a GPU that idles between kernels, or a feature compiled out for this
platform. An op running on the wrong device usually costs more than any kernel is worth tuning
(`levers.md`, "Engine code and GPU kernels").

If no tool shows what you need (per-layer time, expert-cache hit rate inside the engine, I/O queue depth),
building one is legitimate work. Keep it in the working directory and say what it measures.

## 3. A map of directions

Each direction attacks a term in section 1. The examples are illustrations, not the list. Ask the question
for your case; the answer may be something not mentioned here.

| Direction | Question to ask | For instance |
|---|---|---|
| Compute or read less | Which bytes or FLOPs per token are not needed for this output? | lower-bit weights where they matter least, skipping work for easy tokens, smaller KV |
| Move less | Which bytes cross a slow boundary (SSD→RAM, RAM→GPU) more than once? | keeping hot data resident, placement by layer or by expert, fixing a copy the engine makes |
| Move earlier | Can the system know what it needs before it needs it? | prefetching the next layer's or next token's experts, reading ahead on the SSD |
| Overlap | What waits on what, and does it have to? | SSD reads during compute, CPU work during GPU work, pipelining layers |
| Reuse | What is computed or read again that could be kept? | prefix and KV caches, expert caches, cached prompt state between agent turns |
| Guess and verify | Can a cheap guess be checked in one expensive pass? | draft models, MTP heads, lookahead, n-gram drafts from the prompt |
| Change the workload | Can the requests be shaped to fit the hardware better? | batching, scheduling, context trimming, routing that prefers resident experts |
| Change the system | Is the bottleneck in the engine, the OS or the hardware use? | another engine, the wired limit, page-cache behaviour, thread placement |

Combine them: "move earlier" plus "reuse" plus a routing trace is how expert prefetching gets designed.
Several directions change outputs (lower bits, skipping, routing): those are tier 2 (section 5).

## 4. Hypothesis cards

Before building anything beyond a one-flag change, write a card in `PLAN.md`:

```
H<n>: <one-line idea>
  Observed:   <measurement that motivates it, with the run name>
  Term:       <which term from section 1 it shrinks>
  Predicted:  <gain from ceiling math or a simulation, e.g. "hit 0.55 -> 0.80: 9.1 -> 13.4 tok/s ceiling">
  Tier:       0 / 1 / 2 (section 5), and the gate it must pass
  Cost:       <rough effort: a flag, a config, a patch, a new kernel>
  Kill if:    <the result that ends it, e.g. "LFU sim < 0.65" or "no gain beyond noise after 2 A/Bs">
  Sources:    <docs, papers, issues it builds on, with dates>
```

Rank cards by predicted gain × probability ÷ cost. Prefer cheap tests that could kill an expensive idea
(a simulation from a trace, a ceiling calculation, a one-layer prototype) before the expensive build. Put
the card id in the bench config (`"hypothesis": "H7", "tier": 1`) so ledger rows link back to it. Close
every card in `PLAN.md`: accepted, rejected with numbers, or parked with the reason.

## 5. Safety tiers

Freedom to try anything is safe only if the proof scales with the risk.

| Tier | What changes | Examples | Gate before "accepted" |
|---|---|---|---|
| 0 | settings only | flags, engine choice, quant already published, wired limit | ctl/cand/ctl with bench.py; stability gates (SKILL.md) |
| 1 | engine code, same outputs intended | a faster kernel, a new cache, prefetching, a memory-placement patch | tier 0, plus `quality.py compare --tier 1` against the unpatched engine, with a second baseline run as the noise floor (`--noise`). Kernel changes also need a bit-exact or tight-tolerance unit test at every shape served. |
| 2 | outputs change on purpose | cache-aware routing, expert skipping, a lower-bit mix you made, pruned vocab | tier 0, plus `quality.py compare --tier 2 --ppl-ref X --ppl-cand Y`: a task set the baseline mostly answers correctly and big enough to resolve the tolerance, plus perplexity on workload-like text (`quality.py ppl-mlx --patch`, or `llama-perplexity`). INCONCLUSIVE is not a pass. Report quality next to speed. Only if the user's constraints allow lossy trades (SKILL.md step 0); otherwise propose it and stop. |

A tier-1 change that fails its gate is a bug, not a trade. Do not relabel it as tier 2 to pass.

Engine changes:

- Work in a clone inside the working directory; keep the unpatched build for the A/B.
- Keep each change as a patch file named after its card (`patches/H7-expert-lfu.diff`), on a pinned upstream
  commit. A published result built on it is a "patched engine" (`publishing.md`).
- Profile by stage before rewriting a kernel. If the stage is already near its ceiling, stop.
- Time-box: if a card has used its budget without a measurable step forward, park it with what you learned.

## 6. Research

You may search documentation, release notes, source code, issues, papers and forums. Do it on purpose,
not by default:

- **Engine facts:** before relying on a flag, a supported architecture or a behaviour recorded in
  `engines.md` or `levers.md`, check the engine's current docs, release notes or source. Those references
  are dated; the engine has probably moved.
- **After diagnosis:** once you know which term dominates, search for work on that term ("MoE expert
  offloading prefetch", "speculative decoding Apple Silicon", "KV cache quantization quality"). Searching
  before diagnosis finds what is popular, not what applies.
- **When stuck:** after two or three of your own cards fail on the same term, look for who has solved it.
- **Before patching an engine:** search its open and merged PRs and issues for the same op or feature. A
  newer build or an open PR may already do it, often more thoroughly. Respect the project's contribution
  rules (some forbid duplicate PRs or unsolicited reports from agents).

Weigh what you find:

1. Official docs and source code (what the code does today).
2. Papers (methods; their numbers are usually on datacentre GPUs).
3. Maintainer comments in issues and PRs.
4. Blogs, forums, social posts.

Every external claim is a hypothesis until measured here. A "2× on H100" says little about a bandwidth-poor
M-series chip: redo the arithmetic with section 1 and this machine's numbers. Record claims with their
source, date and hardware, tagged like the rest of the references (`[paper, GPU]`, `[vendor claim]`,
`[forum, M3 Max]`). Write what you looked for and what you found in `PLAN.md`, dead ends included.

Safety when research leads to code:

- Downloaded repos, forks, scripts and weights are untrusted. Put each in its own new directory, read
  install and build scripts before running them, never pipe a download into a shell.
- Pin anything you adopt to a commit or revision, and record it.
- Never put the user's name, machine identifiers, paths or project details into searches, issues or forms,
  and never sign up for or post to anything on your own.
- Downloads cost disk: check free space against the watchdog floor first, and delete what you no longer
  need at the end (report it).

## 7. A worked line of reasoning (illustration, not a recipe)

A 35B MoE streams from the SSD on a 16 GB Mac at 8 tok/s.

1. `decode_profile.py` says the SSD is busy ~60% of each token; the GPU is idle much of the time.
2. So the term is SSD reads. Directions: move less (keep more experts resident), move earlier (prefetch),
   overlap (read while computing), change the workload (route to resident experts).
3. `routing_trace.py` on real agent prompts: hottest 25% of experts take 55% of activations; LFU at 25% hits
   0.72; consecutive tokens share 40% of experts; the hot set is stable across prompts (Jaccard 0.6).
4. `ceiling.py` with `expert_cache_hit` 0.72 vs today's estimate gives the predicted ceiling for a card.
5. Research: does this engine already have an expert cache, and with what policy? Is there published work on
   expert prefetching for decode on unified memory?
6. Cards, cheapest first: the engine's existing cache-size setting (tier 0); an LFU expert cache or a
   next-token prefetch in the engine (tier 1); routing biased toward resident experts (tier 2, only with
   the user's consent and the quality gate).

Another run of the same reasoning might find that the GPU is idle because of per-token syncs, and the right
card is something else entirely. Follow the measurements.
