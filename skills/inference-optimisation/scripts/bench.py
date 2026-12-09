#!/usr/bin/env python3
"""Hill-climb benchmark for an OpenAI-compatible LLM server on an Apple Silicon Mac (llama.cpp llama-server,
oMLX, mlx-lm, Kapitsa, ...). Standard library only; runs on the system /usr/bin/python3 (3.9).

  python3 bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6]
  python3 bench.py show [ledger.jsonl]

Config (JSON; keys starting with "_" are comments):
  name               unique run name (ledger key)
  base_url           e.g. "http://127.0.0.1:8090" (always give the server an explicit --port)
  model              served model name
  launch             optional foreground server argv. Started with Popen in its own process group, output to
                     runs-NAME.server.log. Omit to benchmark an already-running server (no-launch mode).
  cwd, env           optional working directory and extra environment variables for `launch`
  stop               optional argv run before the group is signalled (SIGTERM, drain, then SIGKILL)
  stop_timeout_s     SIGTERM -> SIGKILL wait (default 30)
  health_timeout_s   default 900
  context            the server's context in tokens (e.g. llama-server -c). Prompts that would not fit are not
                     sent: CTX_OVERFLOW. Strongly recommended; without it nothing is checked.
  concurrency        N for the cN test (default 1 = skipped)
  prefill_lengths    cold-prefill prompt sizes (default: about context/32, /8, /2, min 512)
  prefill_budget_s   skip a prefill length whose predicted time exceeds this (default 1800): PREFILL_SKIPPED
  max_tokens         decode request length (default 512)
  extra_body         merged into every request, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
  temperature        default 0.6
  thinking           true: also report final_answer_s (time to the first answer token after the reasoning)
  depth_lengths      decode-at-depth prompt sizes, 256 tokens generated after each (default [context/4])
  warm_followup_length  document size for cold vs warm follow-up TTFT (default min(context/4, 8192); 0 = skip)
                     prefill_lengths / depth_lengths: an explicit [] turns that phase off.
                     The phase measures a branch-off (same document, new question; warm TTFT is the median of 3)
                     and an appended turn (previous answer included, as agents send): turn2_*.
  cache_soak         N: after the warm phase, send N distinct ~warm_followup_length conversations so the
                     engine's prompt cache grows as in a day of use (default 0 = off). Use it as a stability
                     gate for any engine with a prefix cache: an unbounded cache ends in MEM_CAP or METAL_OOM.
  needle_max_tokens  answer budget for needle questions (default 32/96; 768 when thinking is true)
  request_timeout_s  fixed per-request timeout; default scales with prompt size / measured prefill rate
  --long N           one cold N-token document: prefill + exact needle retrieval, then a warm follow-up on the
                     same document: warm TTFT, cached tokens and decode at depth (one cold prefill in total)
  require_ac         refuse to run on battery (default true; desktops have no battery and always pass). With
                     false, the run proceeds, rows carry ON_BATTERY and ok stays true: compare them only with
                     rows run under the same flag.
  allow_low_power    allow Low Power Mode (default false)
  wired_limit_mb     optional: set iogpu.wired_limit_mb via `sudo -n sysctl`, read back, refuse on mismatch
                     (WIRED_MISMATCH), restore the previous value at exit. Needs a sudoers rule for exactly
                     /usr/sbin/sysctl iogpu.wired_limit_mb=*. The read-back value is stored in every row.
  memory             {cap_gib, swap_growth_gib, pressure_critical_s, min_free_disk_gib, interval_s, probe}
                     (probe: optional argv printing bytes; default = footprint of the server's process group)
  cooldown           {enabled, delta_c, timeout_s, fallback_sleep_s, idle_c}
  min_avail_gib      optional memory gate: before launch, wait (up to mem_wait_s, default 1800) until this much
                     memory is available (free + inactive + speculative + purgeable), else refuse with LOW_MEM
  purge_before       optional: `sudo -n /usr/sbin/purge` before launch, so every arm starts with an empty page
                     cache (use for models streamed from the SSD; a just-downloaded file is otherwise warm)
  model_file         path of the weights file, for SSD read / file size and the fit guess
  engine_build       string, or argv whose first output line is recorded (e.g. ["llama-server", "--version"])
  hypothesis, tier   optional: the hypothesis card id (e.g. "H7") and safety tier (0 settings, 1 same-output
                     engine change, 2 output-changing) from references/discovery.md; copied into the row

Derived default thresholds (all relative to `macprobe.py inventory`; any config value overrides):
  GPU budget         iogpu.wired_limit_mb if non-zero, else an estimate of the macOS default:
                     2/3 of RAM up to 36 GB, 3/4 above.
  "fits"             model_file size + 1 GB <= GPU budget (assumed true when model_file is not given)
  memory.cap_gib     GPU budget + max(1, 10% of RAM), in GiB (process-group phys_footprint, includes Metal)
  memory.swap_growth_gib  swap growth since run start: max(1, 25% of RAM) if the model fits,
                     max(2, 50% of RAM) if it streams from the SSD
  memory.pressure_critical_s  30 (kern.memorystatus_vm_pressure_level == 4 for this long trips PRESSURE)
  memory.min_free_disk_gib    max(5, RAM) capped at 50; for streamed models at least the model size (cap 50)
  memory.interval_s  2
  cooldown.delta_c   5 C above the machine's own idle GPU temperature (the lowest idle reading seen, stored in
                     ~/.cache/inference-optimisation/idle_temp.json, shared by every work directory)
  cooldown.timeout_s 900 without fans (MacBook Air), 300 with fans; also ends early once the temperature has
                     stopped falling for 3 minutes on an idle GPU
  cooldown.fallback_sleep_s   without macmon: 180 without fans, 60 with fans (flag NO_TEMP)
Preflight refusals (a ledger row with ok=false is still written): ON_BATTERY, LOW_POWER, DISK_LOW,
PRESSURE (already critical), WIRED_MISMATCH, port already serving (when `launch` is set without `stop`).

Measurements (token counts always come from the server's usage, never from streamed chunks):
  startup_s, ttft_short_ms, c1_decode (median of --reps), c1_all, c<N>_aggregate, c<N>_per_stream,
  prefill_<L> / prefill_<L>_tokens, cold_ttft_s / warm_ttft_s / warm_ttft_ms(_all) / cached_tokens,
  turn2_ttft_ms / turn2_prompt_tokens / turn2_cached_tokens / turn2_uncached_tokens, cache_soak_footprint_gib, depth_<L>_decode, final_answer_s,
  long {...} (--long), mem_peak_gib, wired_mb, swap_growth_gb, pressure_max, gpu_temp_start_c, gpu_temp_max_c,
  ssd_read_gb, ssd_read_x_file (process logical reads, page-cache hits included), disk_read_sys_gb
  (physical reads by the whole machine, IOBlockStorageDriver), engine_build, machine {chip, tier, ram_gb, gpu_cores, macos}, ok, error, flags.
Flags: LOOP, REQ_FAIL, ON_BATTERY, LOW_POWER, MEM_CAP, SWAP_GROWTH, PRESSURE, DISK_LOW, METAL_OOM, SERVER_DEAD,
  CTX_OVERFLOW, NO_USAGE, NO_TEMP, COOLDOWN_TIMEOUT, WIRED_MISMATCH, PREFILL_SKIPPED, VM_RUNNING (a VM held
  unified memory at launch; `vms` lists them; compare only with arms run under the same condition), PURGE_FAILED,
  LOW_MEM (memory gate timed out).
Each phase fails on its own; once the server is dead (process exited, METAL_OOM) or the watchdog tripped,
nothing further is measured or scored. The launched server is stopped at the end of every run.
Results are appended to ledger.jsonl in the current directory.
"""
import atexit, json, os, random, signal, statistics, string, subprocess, sys, threading, time
import urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import macprobe

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()
NEEDLE_Q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
OOM_MARKERS = ("kIOGPUCommandBufferCallbackErrorOutOfMemory", "Insufficient Memory")
GIB = 2 ** 30


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class ReqError(Exception):
    def __init__(self, status, body):
        super().__init__("HTTP %s: %s" % (status, body[:300]))
        self.status, self.body = status, body


class CtxOverflow(Exception):
    pass


class Server:
    def __init__(self, cfg):
        self.cfg, self.base = cfg, cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")

    def get(self, path, timeout=5):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self):
        try:
            d = self.get("/v1/models")
            if (isinstance(d.get("data"), list) and d["data"]) or d.get("id"):
                return True
        except Exception:
            pass
        try:
            d = self.get("/health")
            return str(d.get("status", "ok")).lower() not in ("loading", "error", "starting")
        except Exception:
            return False

    def _post(self, body, timeout):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            try:
                txt = e.read().decode("utf-8", "replace")
            except Exception:
                txt = ""
            raise ReqError(e.code, txt)

    def chat(self, prompt, max_tokens, temperature=None, timeout=7200, messages=None):
        body = {"model": self.cfg["model"], "messages": messages or [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature}
        body.update(self.cfg.get("extra_body", {}))
        t0 = time.monotonic(); t_first = None; t_answer = None; text = []; answer = []; usage = {}; timings = {}
        finish = None
        with self._post(body, timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("error"):
                    err = ev["error"]
                    msg = err.get("message", json.dumps(err)) if isinstance(err, dict) else str(err)
                    raise ReqError(err.get("code", 500) if isinstance(err, dict) and isinstance(err.get("code"), int) else 500,
                                   "stream error: " + msg)
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    finish = ch.get("finish_reason") or finish
                    d = ch.get("delta") or {}
                    content = d.get("content") or ""
                    piece = content + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if piece:
                        now = time.monotonic()
                        if t_first is None:
                            t_first = now
                        text.append(piece)
                    if content:
                        answer.append(content)
                        joined = "".join(answer)
                        if t_answer is None and ("<think>" not in joined or "</think>" in joined):
                            after = joined.split("</think>", 1)[-1]
                            if after.strip():
                                t_answer = time.monotonic()
        t_end = time.monotonic()
        txt = "".join(text)
        if not txt and not (usage.get("completion_tokens") or 0):
            raise ReqError(0, "empty response: no tokens and no usage (finish_reason %r)" % finish)
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        no_usage = False
        if pt is None or ct is None:
            try:
                rb = dict(body); rb["stream"] = False; rb.pop("stream_options", None)
                with self._post(rb, timeout) as r2:
                    d2 = json.loads(r2.read() or b"{}")
                u2 = d2.get("usage") or {}
                pt = pt if pt is not None else u2.get("prompt_tokens")
                if ct is None:
                    if finish == "length":
                        ct = max_tokens
                    else:
                        msg = ((d2.get("choices") or [{}])[0].get("message") or {})
                        t2 = (msg.get("content") or "") + (msg.get("reasoning_content") or msg.get("reasoning") or "")
                        if t2 and t2.strip() == txt.strip():
                            ct = u2.get("completion_tokens")
            except Exception:
                pass
            no_usage = pt is None or ct is None
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None:
            cached = timings.get("cache_n")
        return {"ttft": t_first - t0, "decode": decode, "completion_tokens": ct, "prompt_tokens": pt,
                "wall": t_end - t0, "t0": t0, "t_end": t_end, "text": txt, "no_usage": no_usage,
                "final_answer_s": (t_answer - t0) if t_answer else None, "cached_tokens": cached}


def looping(text, n=8, thresh=0.5):
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def needle_tokens(cfg, base):
    if cfg.get("needle_max_tokens"):
        return int(cfg["needle_max_tokens"])
    return 768 if cfg.get("thinking") else base


def document(tokens, seed, needles=3, tpw=1.6, question=NEEDLE_Q, unique=True):
    rng = random.Random(seed)
    n_words = max(1, int(tokens / tpw))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, ". The secret code number %d is %s. " % (i + 1, c))
    head = "[doc %s-%s] " % (seed, time.time_ns() if unique else 0)
    return head + " ".join(words) + (question or ""), codes


def on_ac():
    return macprobe.power()["on_ac"]


class MemWatch(threading.Thread):

    def __init__(self, mcfg, on_trip, pid_fn=None):
        super().__init__(daemon=True)
        self.mcfg, self.on_trip, self.pid_fn = mcfg, on_trip, pid_fn
        self.peak, self.tripped, self.reasons, self.stop = 0, False, [], threading.Event()
        self.swap0 = macprobe.swap()[1]
        self.swap_growth, self.pressure_max, self.temp_max, self.disk_min = 0, macprobe.pressure(), None, None
        self.crit_since = None

    def sample_temp(self):
        t = macprobe.temps()
        if t and t.get("gpu_temp_c") is not None:
            self.temp_max = t["gpu_temp_c"] if self.temp_max is None else max(self.temp_max, t["gpu_temp_c"])

    def trip(self, flag, msg):
        if flag not in self.reasons:
            self.reasons.append(flag)
        if not self.tripped:
            self.tripped = True
            log("WATCHDOG %s: %s" % (flag, msg))
            try:
                self.on_trip()
            except Exception as e:
                log("stop after trip failed:", repr(e))

    def run(self):
        m, tick = self.mcfg, 0
        cap = m["cap_gib"] * GIB
        while not self.stop.wait(m.get("interval_s", 2)):
            tick += 1
            try:
                b = 0
                if m.get("probe"):
                    b = int(subprocess.run(m["probe"], capture_output=True, text=True, timeout=30).stdout.strip() or 0)
                elif self.pid_fn and self.pid_fn():
                    b = macprobe.footprint_bytes(self.pid_fn())
                self.peak = max(self.peak, b)
                growth = macprobe.swap()[1] - self.swap0
                self.swap_growth = max(self.swap_growth, growth)
                pr = macprobe.pressure()
                self.pressure_max = max(self.pressure_max, pr)
                free = macprobe.disk("/")[1]
                self.disk_min = free if self.disk_min is None else min(self.disk_min, free)
                if tick % 5 == 1:
                    self.sample_temp()
            except Exception:
                continue
            if b > cap:
                self.trip("MEM_CAP", "footprint %.1f GiB > %.1f GiB" % (b / GIB, cap / GIB))
            if growth > m["swap_growth_gib"] * GIB:
                self.trip("SWAP_GROWTH", "swap grew %.1f GiB > %.1f GiB" % (growth / GIB, m["swap_growth_gib"]))
            if pr >= 4:
                self.crit_since = self.crit_since or time.monotonic()
                if time.monotonic() - self.crit_since >= m["pressure_critical_s"]:
                    self.trip("PRESSURE", "memory pressure critical for %ds" % m["pressure_critical_s"])
            else:
                self.crit_since = None
            if free < m["min_free_disk_gib"] * GIB:
                self.trip("DISK_LOW", "free disk %.1f GiB < %.1f GiB" % (free / GIB, m["min_free_disk_gib"]))


class ServerProc:

    def __init__(self, cfg, log_path):
        self.cfg, self.log_path, self.p, self.stopped = cfg, log_path, None, False

    def start(self):
        lf = open(self.log_path, "w")
        env = None
        if self.cfg.get("env"):
            env = dict(os.environ)
            env.update({k: str(v) for k, v in self.cfg["env"].items()})
        self.p = subprocess.Popen(self.cfg["launch"], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  start_new_session=True, cwd=self.cfg.get("cwd"), env=env)
        lf.close()
        return self.p.pid

    def dead(self):
        return self.p is not None and self.p.poll() is not None

    def log_text(self, limit=4 * 2 ** 20):
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - limit))
                return f.read().decode("utf-8", "replace")
        except Exception:
            return ""

    def oom_in_log(self):
        t = self.log_text()
        return any(k in t for k in OOM_MARKERS)

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        if self.cfg.get("stop"):
            try:
                subprocess.run(self.cfg["stop"], capture_output=True, timeout=120)
            except Exception as e:
                log("stop command failed:", repr(e))
        if self.p is None or self.p.poll() is not None:
            return
        pgid = self.p.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
        try:
            self.p.wait(timeout=self.cfg.get("stop_timeout_s", 30))
        except subprocess.TimeoutExpired:
            log("server did not exit after SIGTERM; SIGKILL to process group", pgid)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass
        try:
            self.p.wait(timeout=10)
        except Exception:
            pass


def listening_pid(base_url):
    try:
        port = urllib.parse.urlparse(base_url).port or 80
    except Exception:
        return None
    out = macprobe.run(["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN", "-t"], timeout=10).split()
    return int(out[0]) if out else None


def path_gb(path):
    if not path or not os.path.exists(path):
        return None
    if os.path.isfile(path):
        return os.path.getsize(path) / 1e9
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e9


def engine_build(cfg):
    eb = cfg.get("engine_build")
    if isinstance(eb, list):
        lines = [l.strip() for l in macprobe.run(eb, timeout=20, stderr=True).splitlines() if l.strip()]
        return next((l for l in lines if "version" in l.lower() or "build" in l.lower()), lines[0] if lines else None)
    return eb


def cooldown(cfg, prof, flags, res):
    cc = cfg.get("cooldown", {})
    if not cc.get("enabled", True):
        return
    fans = prof.get("fans", True)
    t = None
    for _ in range(6):
        t = macprobe.temps()
        if t and t.get("gpu_temp_c") is not None:
            break
        time.sleep(5)
    if not t or t.get("gpu_temp_c") is None:
        s = cc.get("fallback_sleep_s", 60 if fans else 180)
        log("macmon not available: fixed cooldown sleep %ss (NO_TEMP)" % s)
        flags.append("NO_TEMP")
        time.sleep(s)
        return
    key = "%s|%s" % (prof.get("chip"), prof.get("mac_model"))
    store = os.path.expanduser("~/.cache/inference-optimisation/idle_temp.json")
    try:
        idle_db = json.load(open(store))
    except Exception:
        idle_db = {}
    idle = cc.get("idle_c", idle_db.get(key))
    if (t.get("gpu_active_ratio") or 0) < 0.15 and (idle is None or t["gpu_temp_c"] < idle) and "idle_c" not in cc:
        idle = t["gpu_temp_c"]
        idle_db[key] = idle
        try:
            os.makedirs(os.path.dirname(store), exist_ok=True)
            json.dump(idle_db, open(store, "w"))
        except Exception:
            pass
        log("idle GPU baseline recorded: %.1f C" % idle)
    if idle is None:
        idle = t["gpu_temp_c"]
        log("warning: GPU busy (active %.2f) and no idle baseline; cooldown gate is a no-op" % (t.get("gpu_active_ratio") or 0))
    target = idle + cc.get("delta_c", 5)
    timeout = cc.get("timeout_s", 300 if fans else 900)
    t0, hist = time.monotonic(), []
    cur = t["gpu_temp_c"]
    while cur > target:
        hist.append((time.monotonic(), cur))
        old = [c for (ts, c) in hist if time.monotonic() - ts >= 180]
        if old and old[-1] - cur < 0.5 and (t.get("gpu_active_ratio") or 0) < 0.15:
            log("GPU temperature flat at %.1f C for 3 min (target %.1f): treating as cooled" % (cur, target))
            break
        if time.monotonic() - t0 > timeout:
            log("cooldown timeout: GPU %.1f C > target %.1f C" % (cur, target))
            flags.append("COOLDOWN_TIMEOUT")
            break
        time.sleep(10)
        t = macprobe.temps() or t
        cur = t.get("gpu_temp_c") or cur
    res["cooldown_wait_s"] = round(time.monotonic() - t0)
    res["gpu_temp_start_c"] = cur
    res["gpu_active_start"] = t.get("gpu_active_ratio")


def set_wired(want):
    prev = macprobe.wired_limit_mb()
    if prev != want:
        macprobe.run(["sudo", "-n", "/usr/sbin/sysctl", "iogpu.wired_limit_mb=%d" % want], timeout=20)
    return macprobe.wired_limit_mb(), prev


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6):
    macprobe.require_apple_silicon()
    cfg = json.load(open(cfg_path))
    srv, flags, errors = Server(cfg), [], {}
    res = {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    prof = macprobe.profile(with_engines=False)
    res["machine"] = macprobe.machine_summary(prof)
    res["engine_build"] = engine_build(cfg)
    for k in ("hypothesis", "tier"):
        if cfg.get(k) is not None:
            res[k] = cfg[k]
    ctx = cfg.get("context")
    max_tokens = int(cfg.get("max_tokens", 512))

    model_gb = path_gb(cfg.get("model_file"))
    if cfg.get("wired_limit_mb"):
        prof = dict(prof, gpu_budget_mb=int(cfg["wired_limit_mb"]), gpu_budget_source="config_wired_limit")
    fits = model_gb is None or model_gb + 1 <= prof["gpu_budget_mb"] * 2 ** 20 / 1e9
    limits = macprobe.derived_limits(prof, model_gb, fits)
    limits.update(cfg.get("memory", {}))
    res["limits"] = {k: v for k, v in limits.items() if k != "probe"}

    def refuse(flag, msg):
        log("REFUSING:", msg)
        flags.append(flag)
        res.update(ok=False, error="preflight: " + msg)
        res["wired_mb"] = macprobe.wired_limit_mb()
        finish(res, flags, None)
        sys.exit(1)

    pw = macprobe.power()
    if cfg.get("require_ac", True) and not pw["on_ac"]:
        refuse("ON_BATTERY", "on battery power (require_ac); plug in, or set require_ac false and label the run")
    if pw["low_power"] and not cfg.get("allow_low_power", False):
        refuse("LOW_POWER", "Low Power Mode is on (the user's setting; this script never changes it)")
    res["avail_mem_gib_start"] = round(macprobe.available_bytes() / GIB, 2)
    vm = macprobe.vms()
    if vm:
        res["vms"] = vm
        flags.append("VM_RUNNING")
        log("WARNING: virtual machine(s) running, taking unified memory:", vm)
    free = macprobe.disk("/")[1]
    if free < limits["min_free_disk_gib"] * GIB:
        refuse("DISK_LOW", "free disk %.1f GiB < floor %.1f GiB" % (free / GIB, limits["min_free_disk_gib"]))
    if macprobe.pressure() >= 4:
        refuse("PRESSURE", "memory pressure is already critical before the run")
    if cfg.get("wired_limit_mb") is not None:
        want = int(cfg["wired_limit_mb"])
        got, prev = set_wired(want)
        if prev != want and got == want:
            atexit.register(lambda: macprobe.run(["sudo", "-n", "/usr/sbin/sysctl", "iogpu.wired_limit_mb=%d" % prev]))
        if got != want:
            refuse("WIRED_MISMATCH", "iogpu.wired_limit_mb reads %d, config wants %d (sudo -n not allowed?)" % (got, want))
    res["wired_mb"] = macprobe.wired_limit_mb()

    proc = ServerProc(cfg, "runs-%s.server.log" % cfg["name"]) if cfg.get("launch") else None
    if proc:
        if srv.healthy() or listening_pid(srv.base):
            if not cfg.get("stop"):
                refuse("REQ_FAIL", "something already serves %s; stop it or add a `stop` command" % srv.base)
            subprocess.run(cfg["stop"], capture_output=True, timeout=120)
            for _ in range(60):
                if not srv.healthy() and not listening_pid(srv.base):
                    break
                time.sleep(1)
        atexit.register(proc.stop)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, f: sys.exit(128 + s))

    cooldown(cfg, prof, flags, res)
    if cfg.get("purge_before"):
        try:
            r = subprocess.run(["sudo", "-n", "/usr/sbin/purge"], capture_output=True, timeout=300)
            res["purged"] = r.returncode == 0
        except Exception:
            res["purged"] = False
        if not res["purged"]:
            flags.append("PURGE_FAILED")
        log("page cache purged" if res["purged"] else "purge failed (needs a `sudo -n /usr/sbin/purge` rule)")
    need = cfg.get("min_avail_gib")
    if need:
        wait_s, t0 = cfg.get("mem_wait_s", 1800), time.monotonic()
        avail = macprobe.available_bytes() / GIB
        while avail < need and time.monotonic() - t0 < wait_s:
            log("memory gate: %.1f GiB available < %.1f GiB, waiting (VMs: %s)" % (avail, need, macprobe.vms()))
            time.sleep(60)
            avail = macprobe.available_bytes() / GIB
        res["mem_wait_s"] = round(time.monotonic() - t0)
        if avail < need:
            res["avail_mem_gib_launch"] = round(avail, 2)
            refuse("LOW_MEM", "only %.1f GiB available after %ds (min_avail_gib %.1f)" % (avail, wait_s, need))
    res["avail_mem_gib_launch"] = round(macprobe.available_bytes() / GIB, 2)
    pw = macprobe.power()
    if cfg.get("require_ac", True) and not pw["on_ac"]:
        refuse("ON_BATTERY", "lost AC power during the pre-launch waits (require_ac)")
    if pw["low_power"] and not cfg.get("allow_low_power", False):
        refuse("LOW_POWER", "Low Power Mode turned on during the pre-launch waits")

    pid_box = {"pid": None}
    watch = MemWatch(limits, proc.stop if proc else (lambda: None), pid_fn=lambda: pid_box["pid"])
    state = {"dead": False}
    disk0 = None
    sysdisk0 = macprobe.system_disk_read_bytes()
    if proc:
        t0 = time.monotonic()
        pid_box["pid"] = proc.start()
        log("launched PID", pid_box["pid"], "log", proc.log_path)
        disk0 = macprobe.diskread_bytes(pid_box["pid"]) or 0
        watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if proc.dead():
                flags.append("METAL_OOM" if proc.oom_in_log() else "SERVER_DEAD")
                res.update(ok=False, error="server exited during startup (see %s)" % proc.log_path)
                return finish(res, flags, watch, proc)
            if time.monotonic() > deadline or watch.tripped:
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch, proc)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        pid_box["pid"] = listening_pid(srv.base)
        disk0 = macprobe.diskread_bytes(pid_box["pid"]) if pid_box["pid"] else None
        watch.start()

    rate = {"prefill": None, "decode": None, "tpw": 1.6, "overhead": 0}

    def timeout_for(tokens, out_tokens):
        if cfg.get("request_timeout_s"):
            return float(cfg["request_timeout_s"])
        pf = rate["prefill"] or 20.0
        dc = rate["decode"] or 2.0
        depth_margin = 1.5 + 2.5 * min(1.0, tokens / 65536.0)
        return 180 + depth_margin * tokens / max(pf, 5.0) + 2.0 * out_tokens / max(dc, 1.0)

    def check_ctx(tokens, out_tokens):
        if ctx and tokens + out_tokens + 32 > ctx:
            raise CtxOverflow("~%d prompt + %d output tokens > context %d" % (tokens, out_tokens, ctx))

    def classify(e):
        if proc and proc.dead():
            return "METAL_OOM" if proc.oom_in_log() else "SERVER_DEAD"
        if isinstance(e, ReqError):
            b = e.body.lower()
            if e.status == 500 and "compute error" in b:
                return "METAL_OOM"
            if any(k in b for k in ("out of memory", "not enough unified memory", "not enough memory",
                                    "insufficient memory", "outofmemory")):
                return "METAL_OOM"
            if proc and proc.oom_in_log():
                return "METAL_OOM"
            if e.status == 404 and not srv.healthy():
                return "METAL_OOM"
            if e.status == 400 and any(k in b for k in ("context", "too long", "exceed", "n_ctx", "maximum")):
                return "CTX_OVERFLOW"
            return "REQ_FAIL"
        if proc and proc.oom_in_log():
            return "METAL_OOM"
        if isinstance(e, (urllib.error.URLError, ConnectionError)) and not srv.healthy():
            return "SERVER_DEAD"
        return "REQ_FAIL"

    def phase(name, fn):
        if state["dead"] or watch.tripped:
            return
        try:
            fn()
        except CtxOverflow as e:
            flags.append("CTX_OVERFLOW"); errors[name] = str(e)
            log("phase %s: CTX_OVERFLOW %s" % (name, e))
        except Exception as e:
            if watch.tripped:
                errors[name] = "stopped by watchdog (%s): %r" % (",".join(watch.reasons), e)
                return
            f = classify(e)
            flags.append(f); errors[name] = "%s: %r" % (f, e)
            log("phase %s failed: %s %r" % (name, f, e))
            if f in ("METAL_OOM", "SERVER_DEAD"):
                state["dead"] = True
                log("server is dead: nothing further is measured")

    def chat(prompt, est_tokens, out_tokens, temperature=None, messages=None):
        check_ctx(est_tokens, out_tokens)
        r = srv.chat(prompt, out_tokens, temperature, timeout=timeout_for(est_tokens, out_tokens), messages=messages)
        if r["no_usage"]:
            flags.append("NO_USAGE")
        return r

    def p_warmup():
        chat("Say hello.", 16, 16)
        r = chat("Reply with the single word: ready", 16, 8)
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)
        rate["overhead"] = r["prompt_tokens"] or 0
        doc, _ = document(512, seed=1, needles=0, question="\n\nReply with the word: ok")
        n_words = len(doc.split())
        r = chat(doc, 900, 4, temperature=0.0)
        if r["prompt_tokens"] and r["prompt_tokens"] > rate["overhead"]:
            rate["tpw"] = max(0.5, (r["prompt_tokens"] - rate["overhead"]) / n_words)
            rate["prefill"] = r["prompt_tokens"] / max(r["ttft"], 1e-3)
        res["tokens_per_word"] = round(rate["tpw"], 3)
        log("calibrated: %.2f tokens/word, ~%s tok/s prefill" % (rate["tpw"], rate["prefill"] and round(rate["prefill"])))

    def p_c1():
        c1, fa = [], []
        for i in range(reps):
            r = chat(PROMPTS[i % len(PROMPTS)], 64, max_tokens)
            if r["decode"]:
                c1.append(round(r["decode"], 2))
            if r["final_answer_s"] is not None:
                fa.append(r["final_answer_s"])
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        rate["decode"] = res["c1_decode"]
        if cfg.get("thinking"):
            res["final_answer_s"] = round(statistics.median(fa), 1) if fa else None
        log("c1 median", res["c1_decode"], c1)

    def p_cn():
        n = int(cfg.get("concurrency", 1))
        if n <= 1 or skip_cn:
            return
        with ThreadPoolExecutor(n) as ex:
            rs = list(ex.map(lambda i: chat(PROMPTS[i % len(PROMPTS)], 64, max_tokens), range(n)))
        toks = sum((x["completion_tokens"] or 0) for x in rs)
        wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
        res["c%d_aggregate" % n] = round(toks / wall, 2)
        res["c%d_per_stream" % n] = [round(x["decode"] or 0, 2) for x in rs]
        log("c%d aggregate" % n, res["c%d_aggregate" % n])

    def lengths_default(fracs, floor=512):
        if not ctx:
            return []
        return sorted(set(max(floor, int(ctx * f)) for f in fracs))

    def p_prefill_one(L):
        def fn():
            if rate["prefill"] and L / rate["prefill"] > cfg.get("prefill_budget_s", 1800):
                flags.append("PREFILL_SKIPPED")
                res["prefill_%d_skipped_est_s" % L] = round(L / rate["prefill"])
                log("prefill ~%d skipped: ~%ds at %.0f tok/s exceeds prefill_budget_s" % (L, L / rate["prefill"], rate["prefill"]))
                return
            prompt, _ = document(L, seed=L, tpw=rate["tpw"])
            r = chat(prompt, L, 1, temperature=0.0)
            res["prefill_%d" % L] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res["prefill_%d_tokens" % L] = r["prompt_tokens"]
            if res["prefill_%d" % L]:
                rate["prefill"] = res["prefill_%d" % L]
            log("prefill ~%d" % L, res["prefill_%d" % L], "tok/s over", r["prompt_tokens"], "tokens")
        return fn

    def p_warm():
        L = int(cfg.get("warm_followup_length", min(ctx // 4, 8192) if ctx else 4096))
        body, _ = document(L, seed=11, tpw=rate["tpw"], question="")
        q2 = "\n\nIn one sentence, what is the most frequent word in the document above?"
        cold = chat(body + NEEDLE_Q, L, needle_tokens(cfg, 32), temperature=0.0)
        qs = [q2, "\n\nIn one sentence, what is the first word of the document above?",
              "\n\nIn one sentence, how long is the document above?"]
        warms = [chat(body + q, L, 32, temperature=0.0) for q in qs]
        warm = sorted(warms, key=lambda r: r["ttft"])[1]
        res["cold_ttft_s"] = round(cold["ttft"], 3)
        res["warm_ttft_s"] = round(warm["ttft"], 3)
        res["warm_ttft_ms"] = round(warm["ttft"] * 1000, 1)
        res["warm_ttft_ms_all"] = [round(r["ttft"] * 1000, 1) for r in warms]
        res["warm_prompt_tokens"] = warm["prompt_tokens"]
        res["cached_tokens"] = warm["cached_tokens"]
        log("warm follow-up ~%d: cold %.2fs warm %.1fms (median of 3) cached %s"
            % (L, cold["ttft"], warm["ttft"] * 1000, warm["cached_tokens"]))
        msgs = [{"role": "user", "content": body + NEEDLE_Q}, {"role": "assistant", "content": cold["text"]},
                {"role": "user", "content": "Thanks. Now answer in one sentence: is any code repeated?"}]
        t2 = chat(None, L + 64, 32, temperature=0.0, messages=msgs)
        res["turn2_ttft_ms"] = round(t2["ttft"] * 1000, 1)
        res["turn2_prompt_tokens"] = t2["prompt_tokens"]
        res["turn2_cached_tokens"] = t2["cached_tokens"]
        if t2["prompt_tokens"] and t2["cached_tokens"] is not None:
            res["turn2_uncached_tokens"] = t2["prompt_tokens"] - t2["cached_tokens"]
        log("appended turn: %.1fms, cached %s of %s prompt tokens" % (t2["ttft"] * 1000, t2["cached_tokens"], t2["prompt_tokens"]))

    def p_cache_soak():
        n = int(cfg.get("cache_soak", 0))
        L = int(cfg.get("warm_followup_length", min(ctx // 4, 8192) if ctx else 4096))
        for i in range(n):
            body, _ = document(L, seed=1000 + i, tpw=rate["tpw"], question="\n\nReply with the word: ok")
            chat(body, L, 8, temperature=0.0)
        res["cache_soak_n"] = n
        res["cache_soak_footprint_gib"] = round(watch.peak / GIB, 2)
        log("cache soak: %d conversations of ~%d tokens, peak footprint %.2f GiB" % (n, L, watch.peak / GIB))

    def p_depth_one(L):
        def fn():
            if rate["prefill"] and L / rate["prefill"] > cfg.get("prefill_budget_s", 1800):
                flags.append("PREFILL_SKIPPED")
                return
            q = "\n\nRetell the document above in your own words, at length, as a long continuous story."
            prompt, _ = document(L, seed=L + 3, tpw=rate["tpw"], question=q)
            r = chat(prompt, L, 256, temperature=0.0)
            res["depth_%d_decode" % L] = r["decode"] and round(r["decode"], 2)
            res["depth_%d_tokens" % L] = r["completion_tokens"]
            log("decode at depth ~%d:" % L, res["depth_%d_decode" % L], "tok/s over", r["completion_tokens"], "tokens")
        return fn

    def p_long():
        body, codes = document(long_ctx, seed=7, tpw=rate["tpw"], question="")
        r = chat(body + NEEDLE_Q, long_ctx, needle_tokens(cfg, 96), temperature=0.0)
        long = {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                "retrieval": "%d/%d" % (sum(c in r["text"] for c in codes), len(codes))}
        res["long"] = long
        log("long cold", long)
        q = "\n\nRetell the document above in your own words, at length, as a long continuous story."
        w = chat(body + q, long_ctx, 256, temperature=0.0)
        long.update(warm_ttft_s=round(w["ttft"], 2), warm_prompt_tokens=w["prompt_tokens"],
                    cached_tokens=w["cached_tokens"], decode=w["decode"] and round(w["decode"], 2),
                    decode_tokens=w["completion_tokens"])
        log("long warm", {k: long[k] for k in ("warm_ttft_s", "cached_tokens", "decode", "decode_tokens")})

    phase("warmup", p_warmup)
    phase("c1", p_c1)
    phase("cN", p_cn)
    pre = cfg["prefill_lengths"] if "prefill_lengths" in cfg else (
        lengths_default((1 / 32.0, 1 / 8.0, 1 / 2.0)) or [2048, 8192])
    for L in pre:
        phase("prefill_%d" % L, p_prefill_one(int(L)))
    if cfg.get("warm_followup_length", 1) != 0:
        phase("warm_followup", p_warm)
    if cfg.get("cache_soak"):
        phase("cache_soak", p_cache_soak)
    depths = cfg["depth_lengths"] if "depth_lengths" in cfg else lengths_default((1 / 4.0,), floor=1024)
    for L in depths:
        phase("depth_%d" % L, p_depth_one(int(L)))
    if long_ctx:
        phase("long", p_long)

    if disk0 is not None and pid_box["pid"]:
        d1 = macprobe.diskread_bytes(pid_box["pid"])
        if d1 is not None:
            res["ssd_read_gb"] = round((d1 - disk0) / 1e9, 2)
            if model_gb:
                res["ssd_read_x_file"] = round((d1 - disk0) / 1e9 / model_gb, 2)
    sysdisk1 = macprobe.system_disk_read_bytes()
    if sysdisk0 is not None and sysdisk1 is not None:
        res["disk_read_sys_gb"] = round((sysdisk1 - sysdisk0) / 1e9, 2)
    if proc and proc.dead() and not state["dead"] and not watch.tripped:
        flags.append("METAL_OOM" if proc.oom_in_log() else "SERVER_DEAD")
        state["dead"] = True
    res["ok"] = not errors and not state["dead"] and not watch.tripped
    if errors:
        res["error"] = errors
    return finish(res, flags, watch, proc, cfg.get("require_ac", True))


def finish(res, flags, watch, proc=None, require_ac=True):
    if watch:
        watch.stop.set()
        watch.sample_temp()
        res["mem_peak_gib"] = round(watch.peak / GIB, 2)
        res["swap_growth_gb"] = round(watch.swap_growth / 1e9, 2)
        res["pressure_max"] = watch.pressure_max
        res["gpu_temp_max_c"] = watch.temp_max
        if watch.tripped:
            flags.extend(watch.reasons); res["ok"] = False
    if proc:
        proc.stop()
    pw = macprobe.power()
    if not pw["on_ac"]:
        flags.append("ON_BATTERY")
        if require_ac:
            res["ok"] = False
    if pw["low_power"]:
        flags.append("LOW_POWER")
    res.setdefault("wired_mb", macprobe.wired_limit_mb())
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def show(path="ledger.jsonl"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode"] + agg + pre + ["ttft_short_ms", "warm_ttft_ms", "turn2_uncached_tokens", "startup_s", "mem_peak_gib",
                                        "swap_growth_gb", "gpu_temp_max_c", "wired_mb"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(d["name"][:24].ljust(24) + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys) + "  " + ",".join(d.get("flags", [])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "show"):
        sys.exit(__doc__)
    if a[0] == "show":
        show(*(a[1:2]))
    else:
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        run(a[1], long_ctx=int(opt("--long")) if opt("--long") else None, skip_cn="--skip-cN" in a, reps=int(opt("--reps", 6)))
