# Mac gotchas

These were found the hard way. Versions matter; re-check on newer releases.

Each item says where it applies: **all Macs**, **small memory** (the model is near the GPU budget), or **fanless** (MacBook Air and other passively cooled machines). Evidence comes from a MacBook Air M4 (base, 8-core GPU), 16 GB, fanless, macOS 26.3, Nov 2026 ("M4 Air 16 GB") unless stated.

## General (all Macs)

- **A second engine, or a stray benchmark still running,** silently halves results or pushes the machine into swap. Lock with `scripts/queue.sh`, which fails loudly (exit 75) if the lock is held.
- **Something already listening on the port.** `bench.py` refuses to launch if a server already answers on `base_url`, unless the config has a `stop` command. Stop the old server first; never benchmark the wrong process.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test against the engine directly. Retry only on dropped connections, never on timeouts.
- **Long-context timeouts.** A 64K prefill took 20–45 min on streaming engines on the M4 Air 16 GB. Fixed timeouts (600 s or 7200 s) cut runs. `bench.py` scales timeouts by prompt size ÷ measured prefill rate.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and `pgrep -f` can match itself. Kill by PID.
- **Agent restarts kill child processes.** macOS has no `setsid`, `flock` or `timeout`. Detach long queues with `nohup … & disown`; `queue.sh` already runs under `caffeinate -dimsu`.
- **Very large images can crash vision encoders.** Cap the longest edge.

## Memory and Metal

- **Metal OOM looks like an HTTP error, not a crash** (all Macs, mostly small memory).
  - llama.cpp returns `{"code":500,"message":"Compute error."}`, usually at warm-up or first decode. Its log shows `kIOGPUCommandBufferCallbackErrorOutOfMemory`.
  - mlx-lm dies, and every later request returns **404**. That once produced a fake "quality 0/10".
  - `bench.py` classifies both as `METAL_OOM` (also `SERVER_DEAD` for a dead process) and scores nothing from a dead server.
- **The failure mode is swap, not OOM** (small memory). macOS compresses, then swaps to the SSD. Speed collapses and the SSD wears, but nothing is killed. The watchdog trips on swap growth, pressure and free disk, and a trip is a recorded result (`SWAP_GROWTH`, `PRESSURE`, `DISK_LOW`, `MEM_CAP`), not an error.
- **Swap creeps across phases** (small memory). It often stays fine in the speed test and dies in the quality or multi-turn phase, as the prompt cache grows. Track swap *growth since the run started*, not absolute swap: the M4 Air 16 GB already had 2–3 GB of swap in use at idle.
- **`ps` RSS undercounts** (all Macs).
  - Metal allocations show in the physical footprint, not RSS. Use `scripts/macprobe.py mem PID`, which sums the footprint over the server's process group.
  - mmap'd GGUF pages are clean, file-backed and not in the footprint. For streamed models the truth is system-level: `scripts/macprobe.py sample` (memory, swap, pressure, free disk).
  - On the M4 Air 16 GB, peak "system used" of 14–15 GB was normal for every over-memory run.
- **Wired-limit claims must come from a read-back** (all Macs).
  - One earlier harness reported 12 GB in its status messages while every run actually ran at 0. Never report a limit you didn't read back; the ledger stores `wired_mb` from `sysctl -n iogpu.wired_limit_mb`.
  - `sudo -n` must be configured, or the harness asks for a password in the middle of the night. Use a sudoers rule for exactly `/usr/sbin/sysctl iogpu.wired_limit_mb=*`, nothing broader.
  - The setting resets on reboot. `bench.py` restores the previous value at exit; mention any change you leave in place.
- **`macprobe.py inventory` may report an estimated GPU budget.** When the wired limit is 0, `gpu_budget_source` is `macos_default_estimate`. It is a planning number; the read-back value during a run is what counts.

- **A macOS jetsam kill is silent** (small memory, MLX engines). When the footprint of a non-mmap engine plus the kernel's own wired memory (1.8–2.2 GB idle on a 16 GB Mac) exceeds RAM, macOS SIGKILLs the server (exit 137): no error in its log, the client sees an empty response, `bench.py` reports `SERVER_DEAD`. Reproduce by hand and read the exit status. On a 16 GB Mac the practical footprint budget was ~13 GiB however high the wired limit was set: the wired limit caps the GPU, not physical RAM.
- **Transient prefill memory scales with the prefill chunk.** g13 with `--prefill-step 2048` was killed on an 8K prompt that `--prefill-step 512` served (and 512 was also the fastest: 145 vs 138 tok/s at 1024).
- **Prompt-cache snapshots are copies.** Saving a KV snapshot (mid-prefill checkpoints, end-of-turn saves) holds old buffers while the next allocation happens: the spike that killed 32K prompts at 48K context on 16 GB.

## Engines

- **Defaults change between builds.** llama-server's default port has changed, and `--mmap`/`--no-mmap` were replaced by `--load-mode`. Check every flag with `--help` and always pass `--port`.
- **llama.cpp `--cache-ram` default is large** (small memory). On the M4 Air 16 GB, the default caused a swap-growth kill in multi-request phases; 512 kept swap flat (`levers.md`). Also `-ctxcp/--ctx-checkpoints` defaults to 32 state copies on hybrid models.
- **Kapitsa:**
  - **Listens on 0.0.0.0 by default.** Pass `--private` so the server is not exposed to the network.
  - **A catalog model name downloads on first use** (e.g. `35b:16gb`). Point `--model` at a local path, or the "benchmark" becomes a multi-hour download.
  - **Automatic slots silently shrink the context.** With 3 auto slots the per-request KV budget left room for 1,653 tokens; an 8K recall returned HTTP 400. Use `--slots 1` for single-user benchmarks and check the context with a long needle.
- **mlx-lm answers 404 for a wrong model name** (it tries to load it), indistinguishable at a glance from its post-OOM 404. Use the exact id from `/v1/models`.
- **Prefix caches grow with use.** An engine that caches every conversation without a byte cap fills unified memory hours into real use and ends in a Metal OOM (mlx-lm 0.32.2, see `engines.md`). Short benchmarks never show it: run `cache_soak`.
- **Engines without `ignore_eos`** (mlx-lm, oMLX, Kapitsa, Mference) stop early. Use a long-generation prompt and the real `completion_tokens`, never `max_tokens`.
- **Some engines don't send `usage` in the stream.** `bench.py` retries non-streaming and flags `NO_USAGE` if it is still missing.
- **Health endpoints differ.** Some engines have `/v1/models`, some only `/health`, and some return a single model object instead of a `data` list.
- **Chat templates change prompt token counts.** A model with a custom template counted 1,179 tokens for a 1,004-token target. Always report the server's `prompt_tokens`.
- **Homebrew llama.cpp lags releases by 100+ builds.** Build from source when a new architecture needs it, and record the build number in `engine_build`.
- **Fork builds may not compile with the newest macOS/Xcode Metal compiler.** PolyStrata needed a one-line MSL cast fix on macOS 26.3.1. Keep the patch as a diff file and call the result a "patched engine".
- **Features compiled for another platform.** Engines that also target iOS or CUDA can guard a fast path (direct I/O, a fused op) to that platform only; the Mac quietly gets the slow path. Grep the source for platform guards around anything that looks missing.
- **Gather-style kernels are fine at decode and blow up at prefill.** Scratch scales with the batch: one row at decode, hundreds at prefill. Test memory at the largest prefill batch you serve, not only at decode.
- **Speculative decoding needs memory for the draft too** (small memory). On llama.cpp over memory, MTP failed with "Compute error" at warm-up 3 of 3 times.

## The machine

- **Power state moves results** (laptops). Check AC power and **Low Power Mode** (`pmset -g`). Battery charge limiters can also matter.
  - `bench.py` refuses to run on battery (`require_ac`) or in Low Power Mode unless the config sets `allow_low_power`, and flags `ON_BATTERY` / `LOW_POWER`.
  - Low Power Mode can be turned off with `sudo pmset -a lowpowermode 0`, but it is the user's setting. Detect it, flag it, ask before changing it, and restore it afterwards. Never change it silently.
- **Thermal throttling** (fanless above all). On the M4 Air 16 GB the GPU reached about 102 °C on every sustained run. Decode dropped over time: Qwen3.5-9B 13.1 → 11.5 tok/s over 10 min (−12%). Cooling back to idle took 3–15 min. Don't treat 100 °C as an error, but use the cooldown gate between runs (`methodology.md`). Machines with fans need less of this, but still need the check `[expected, not measured]`.
- **Sleep during long queues.** The Mac sleeps mid-run without `caffeinate -dimsu`; `queue.sh` uses it.
- **Background processes** (small memory). A virtualization VM (a container runtime or another agent's sandbox) held 1.8 GB on the M4 Air 16 GB. On small machines that is the difference between fitting and swapping. Check the top memory processes in `macprobe.py inventory` before the baseline. A VM can also **start in the middle of a queue**: Docker Desktop started its VM (1.6–1.7 GB, no containers) at 19:30 on 2026-11-21, and the next PolyStrata run loaded 0 experts into its Metal cache instead of ~1,500, decoded ~25% slower and then failed every 8K request. `ps` RSS showed 0.3 GB for it; its footprint is what counts. `bench.py` now records `vms`, `avail_mem_gib_start` and `avail_mem_gib_launch` and flags `VM_RUNNING`; compare only arms run under the same condition, and quit the VM (with the user's consent) for a hill-climb.
- **macmon sometimes reads ~0 °C** right after the GPU wakes. A cooldown gate that trusts it passes instantly on a hot machine (seen 2026-11-21: `gpu_temp_start_c` 0.1). `macprobe.temps()` treats readings under 10 °C as missing.
- **A VM's memory grows while it works.** The same Docker VM went from 1.6 to 12.1 GiB footprint during a container build started by other software (RSS still 0.15 GB). Available memory at launch fell from ~10 to 5.4 GiB, a control run decoded at half speed and swap grew 3.8 GB. Set `min_avail_gib` in the `bench.py` config: it waits before launch until that much memory is available, then refuses with `LOW_MEM` rather than recording a run that measured memory pressure.
- **Errors inside a 200 stream.** Some engines (PolyStrata) report a failed request as an SSE `error` event in a stream that otherwise looks successful, then answer the non-streaming retry with HTTP 400 "not enough unified memory to grow the Metal attention cache". A harness that only checks the HTTP status records an empty phase as a success. `bench.py` raises on stream `error` events and on empty answers, and classifies "out of memory" / "not enough … memory" messages as `METAL_OOM`.
- **Downloads and disk space** (small SSDs).
  - Home download speed was 1.1–4.8 MB/s, so 20–25 GB took 1.5–5 h. Download in the daytime, with resume (HTTP Range plus a `.part` file), stall detection, SHA-256 against the published hash, and a pinned revision.
  - Swap and SSD streaming both need free disk. Delete one model before fetching the next. `bench.py` refuses below its disk floor (derived from RAM and model size) and flags `DISK_LOW`.
