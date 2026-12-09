# Qualifying and publishing a tuned recipe

A tuned config is only useful if someone else can rebuild it on a Mac and get the same result.

## 1. Land the code

- Commit engine changes and patches to a branch of a public repo, or keep them as diff files in the recipe source. A published build must come from a pinned commit or a pinned release, never a local patch or a dirty tree.
- Put data files the config needs (draft vocabularies, chat templates, configs) in the recipe source.

## 2. Pin and build cleanly

- **Pin everything:**
  - the engine: Homebrew formula version (`brew info --json=v2 FORMULA`), or the build number and source commit for source builds (e.g. llama.cpp build number), plus any patch diff;
  - Python packages by version in a venv (fail the build if `pip freeze` differs);
  - weights by repository revision **and** SHA-256 of each file;
  - macOS version and Xcode/Command Line Tools version for source builds (the Metal compiler changes between releases);
  - the machine: chip and tier, GPU cores, RAM;
  - the wired limit as read back (`sysctl -n iogpu.wired_limit_mb`), Low Power Mode off, AC power.
- **Build from a clean checkout of the exact recipe commit.** Keep the build log as evidence.
- **Build with the same flags you benchmarked** (e.g. `-DGGML_METAL=ON`). Never mix two builds of the same engine.

## 3. Write the launch exactly as benchmarked

- Copy the arguments from the best config, then diff them mechanically. Change nothing "while you're there".
- Keep the explicit `--port` and localhost binding (e.g. Kapitsa `--private`).
- Make advertised numbers true. If a recipe advertises N users at full context, set the engine's slots and pool to that value. Note any difference from what you soak-tested.

### Patched engines and output-changing work

- A recipe that needs engine changes ships the patch files (one per hypothesis card) and the upstream commit they apply to, and is called a "patched engine".
- A tier-2 result (outputs change on purpose: routing, skipping, a custom quant mix) is published with its quality numbers next to the speed: `quality.py compare --tier 2` output and the perplexity comparison, both arms named. Never publish a tier-2 speed-up without them.

## 4. State the machine

A published recipe must say:

- **the machine it was qualified on:** chip, tier, GPU cores, RAM, macOS, fans or fanless;
- **the smallest machine it is expected to fit:** from the "fits?" arithmetic in `ceilings.md` (weights + KV × streams + runtime vs GPU budget), labelled `[expected, not measured]` unless it was actually run there;
- the regime it was qualified in (fits / fits with a raised wired limit / SSD streaming). A recipe qualified as "fits" on a large Mac may stream, swap or OOM on a smaller one.

## 5. Acceptance gates (all required, on the clean build)

1. **Load:** the server becomes healthy, and `/v1/models` (or the engine's health endpoint) lists the model.
2. **Chat:** a short answer with a stop finish.
3. **Reasoning:** thinking separated from content, with the correct answer.
4. **Tools:** a full round trip. The model calls the tool, receives the result, and quotes a code from it.
5. **Context:** a needle in a document at about 85% of the window, answered exactly.
6. **Speed:** single-user decode over the first 30 s after the first token, counted with the server's usage stats, above a floor.

- Also check **vision** if the model has it, plus a **concurrent full-length soak** if the recipe advertises N users at full context.
- Gate the same config more than once if acceptance ramps up (draft methods with warm-up). Never publish a "validated" result from a single wave.
- Record peak physical footprint (`macprobe.py mem`), swap growth, pressure and GPU temperature. Gates that ran with `SWAP_GROWTH`, `PRESSURE`, `METAL_OOM`, `ON_BATTERY` or `LOW_POWER` flags do not count.

## 6. Prove the published build equals the best

- Run `bench.py` back to back on the clean build and your hill-climb best, against interleaved controls, with the cooldown gate on. They should match within noise.
- If they don't, find the difference before publishing.

## 7. Publish

- **Branch from the current main.** Squash-merged repos don't contain your old branch history.
- **Keep any branch that holds a pinned build commit alive.** Deleting it breaks reproducibility, unless the commit is also reachable from main or a PR ref.
- **Evidence to commit:**
  - the gate run JSON;
  - the launch command and its hash;
  - build and server logs (`runs-NAME.server.log`);
  - memory and temperature samples;
  - the vision response;
  - `macprobe.py inventory --json` and `hwmeasure.py --json` output for the machine;
  - the experiment log (`PLAN.md`, `THEORY.md`, ledger).
- **Grep the bundle** for secrets, credential-file paths, tokens, personal emails, home-directory usernames, hostnames and serial numbers before pushing.
- **State in the README** which numbers come from the gates and which from the hill-climb harness, how each was measured (median of N), and on which machine.

## 8. Results card (optional)

- Use medians, not best runs, and show honest `was X → now Y (+Z%)` deltas.
- Label cold vs warm, single runs vs medians, and the machine.
- If you have a house template, change only the values. Render with any headless browser, e.g.:
  ```bash
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --force-device-scale-factor=2 --window-size=1024,574 --screenshot=out.png "file://$PWD/card.html"
  ```
