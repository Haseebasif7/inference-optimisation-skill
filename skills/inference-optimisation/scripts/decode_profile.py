#!/usr/bin/env python3
"""Where does decode time go? Runs one decode on an already-running server while sampling the machine, then
splits the time per token into: weight reads from memory, reads from the SSD, and the rest (compute, CPU work,
kernel launches, syncs, waiting). The output is a measured breakdown plus questions, not a recipe: use it to
pick which term to attack (references/discovery.md).

  python3 decode_profile.py CONFIG.json [--pid PID] [--tokens 512] [--model-json M.json] [--hw hw.json] [--json]

CONFIG.json is a bench.py config (base_url, model, extra_body). The server must already be running; its PID is
found from the port with lsof unless --pid is given. --model-json is the ceiling.py model file (bytes read per
token); --hw is hwmeasure.py --json output (bandwidth_gbs, ssd_gbs). Without them only the raw signals print.
Keep the machine otherwise idle: SSD reads are counted for the whole machine (IOBlockStorageDriver).

Signals: decode tok/s (server usage), GPU active ratio and power (macmon, if installed), server CPU time
(process group, in cores), physical SSD bytes read during the decode, swap growth.
Terms (fractions of the measured time per token; they can overlap, so they need not sum to 1):
  mem_share   bytes read per token from memory / measured bandwidth x tok/s  (= % of the bandwidth ceiling)
  ssd_share   SSD bytes per token / measured SSD bandwidth x tok/s           (time the SSD was busy, if serial)
  other       1 - mem_share - ssd_share, floored at 0: compute, CPU work, launches, syncs, stalls
"""
import json, os, re, statistics, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import macprobe
import bench
import ceiling

PROMPT = ("Write a detailed, multi-section technical essay about how a city water system works, from the "
          "reservoir to the tap and back through wastewater treatment. Do not stop early.")


def pid_from_port(base_url):
    m = re.search(r":(\d+)", base_url.split("//", 1)[-1])
    if not m:
        return None
    out = macprobe.run(["lsof", "-nP", "-iTCP:%s" % m.group(1), "-sTCP:LISTEN", "-t"])
    pids = [int(x) for x in out.split() if x.isdigit()]
    return pids[0] if pids else None


def cpu_seconds(pid):
    total = 0.0
    for p in macprobe.group_pids(pid):
        t = macprobe.run(["ps", "-o", "time=", "-p", str(p)]).strip()
        if not t:
            continue
        parts = t.replace("-", ":").split(":")
        try:
            secs = 0.0
            for x in parts:
                secs = secs * 60 + float(x)
            total += secs
        except ValueError:
            pass
    return total


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.samples = threading.Event(), []

    def run(self):
        while not self.stop.is_set():
            t = macprobe.temps()
            if t:
                self.samples.append(t)
            else:
                self.stop.wait(1.0)


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    cfg = {k: v for k, v in json.load(open(a[0])).items() if not k.startswith("_")}
    srv = bench.Server(cfg)
    if not srv.healthy():
        sys.exit("server at %s is not answering; start it first" % srv.base)
    pid = int(opt("--pid") or 0) or pid_from_port(srv.base)
    tokens = int(opt("--tokens", 512))
    m = None
    if opt("--model-json"):
        m = {k: v for k, v in json.load(open(opt("--model-json"))).items() if not k.startswith("_")}
        if opt("--hw"):
            m.update({k: v for k, v in json.load(open(opt("--hw"))).items()
                      if k in ("bandwidth_gbs", "peak_tflops", "ssd_gbs") and v is not None})

    srv.chat("Say hello.", 16, temperature=0)
    have_macmon = bool(macprobe.have("macmon"))
    s = Sampler()
    if have_macmon:
        s.start()
    d0, c0, sw0 = macprobe.system_disk_read_bytes(), cpu_seconds(pid) if pid else None, macprobe.swap()
    r = srv.chat(PROMPT, tokens, temperature=0)
    d1, c1, sw1 = macprobe.system_disk_read_bytes(), cpu_seconds(pid) if pid else None, macprobe.swap()
    s.stop.set()

    ct, wall = r["completion_tokens"] or 0, r["wall"]
    res = {"decode_tok_s": round(r["decode"], 2) if r["decode"] else None, "completion_tokens": ct,
           "ttft_s": round(r["ttft"], 2), "wall_s": round(wall, 2), "server_pid": pid,
           "flags": [] if have_macmon else ["NO_MACMON"]}
    if s.samples:
        g = [x["gpu_active_ratio"] for x in s.samples if x.get("gpu_active_ratio") is not None]
        w = [x["gpu_power_w"] for x in s.samples if x.get("gpu_power_w") is not None]
        res["gpu_active_ratio"] = round(statistics.median(g), 3) if g else None
        res["gpu_power_w"] = round(statistics.median(w), 2) if w else None
    if c0 is not None and c1 is not None and wall > 0:
        res["server_cpu_cores"] = round((c1 - c0) / wall, 2)
    if d0 is not None and d1 is not None and ct:
        res["ssd_gb_total"] = round((d1 - d0) / 1e9, 3)
        res["ssd_mb_per_token"] = round((d1 - d0) / 1e6 / ct, 2)
    try:
        res["swap_growth_gb"] = round((sw1[1] - sw0[1]) / 1e9, 2)
    except Exception:
        pass
    tps = r["decode"]
    if m and tps and m.get("bandwidth_gbs"):
        ceil = ceiling.decode_ceiling(m, 0, 1.0)
        res["bytes_per_token_gb"] = round(m["bandwidth_gbs"] / ceil, 3)
        res["bandwidth_ceiling_tok_s"] = round(ceil, 1)
        res["mem_share"] = round(tps / ceil, 3)
    if m and tps and m.get("ssd_gbs") and res.get("ssd_mb_per_token") is not None:
        res["ssd_share"] = round(res["ssd_mb_per_token"] / 1000 / m["ssd_gbs"] * tps, 3)
    if "mem_share" in res:
        res["other_share"] = round(max(0.0, 1 - res["mem_share"] - res.get("ssd_share", 0)), 3)
    res["questions"] = questions(res, m)
    if "--json" in a:
        print(json.dumps(res, indent=1))
        return
    for k, v in res.items():
        if k != "questions":
            print("%-24s %s" % (k, v))
    print("\nQuestions this raises (hypotheses to test, not conclusions):")
    for q in res["questions"]:
        print("  - " + q)


def questions(r, m):
    q = []
    mem, ssd, oth = r.get("mem_share"), r.get("ssd_share"), r.get("other_share")
    gpu, cpu = r.get("gpu_active_ratio"), r.get("server_cpu_cores")
    if mem is not None and mem > 1.05:
        return ["Measured decode is %.0f%% of the bandwidth ceiling, which is impossible: the bytes per token in "
                "--model-json or the bandwidth in --hw are wrong (or the engine is not doing what you think, "
                "e.g. a draft model or a cache). Fix the model of the system before using this breakdown."
                % (100 * mem)]
    if mem is None:
        q.append("No ceiling model given: pass --model-json and --hw to split the time into memory / SSD / other.")
    if ssd is not None and ssd > 0.25:
        q.append("The SSD is busy for ~%.0f%% of each token. Which bytes are re-read every token, and could they "
                 "stay resident (expert cache size, placement by layer or by expert, a smaller quant for cold "
                 "experts)? Could reads overlap compute (prefetch the next layer's or next token's experts)? "
                 "A routing trace (routing_trace.py) says how much an expert cache could hit." % (100 * ssd))
    if mem is not None and mem > 0.7:
        q.append("Decode is at %.0f%% of the bandwidth ceiling: little is left from scheduling or kernels. Gains "
                 "must come from reading fewer bytes per token (quant, skipping work) or amortising reads over "
                 "more tokens (speculative decoding, batching)." % (100 * mem))
    if oth is not None and oth > 0.4:
        if gpu is not None and gpu < 0.6 and cpu is not None and cpu > 0.8:
            q.append("%.0f%% of the time is outside memory and SSD reads, the GPU is idle %.0f%% of the time and the "
                     "server burns %.1f CPU cores. What is the CPU doing (offloaded layers, sampling, tokenizer, "
                     "Python overhead, copies)? Can it move to the GPU or overlap with it?"
                     % (100 * oth, 100 * (1 - gpu), cpu))
        elif gpu is not None and gpu < 0.6:
            q.append("%.0f%% of the time is unexplained and the GPU is idle %.0f%% of the time with little CPU work: "
                     "look for waiting: per-token syncs, many small kernel launches, serialized I/O, lock or "
                     "scheduler gaps. A Metal capture or the engine's own timers would show where."
                     % (100 * oth, 100 * (1 - gpu)))
        else:
            q.append("%.0f%% of the time is not weight reads, yet the GPU is busy: kernels are slower than the "
                     "bandwidth allows (dequantisation cost, poor occupancy, attention at depth). Profile by "
                     "kernel before deciding a kernel is worth rewriting." % (100 * oth))
    if r.get("swap_growth_gb") and r["swap_growth_gb"] > 0.2:
        q.append("Swap grew %.2f GB during one decode: the working set does not fit. Reduce it before trusting "
                 "any other number." % r["swap_growth_gb"])
    if not q:
        q.append("No single term dominates. Re-run at depth (long prompt) and at the real workload's answer "
                 "length; the balance shifts with context.")
    return q


if __name__ == "__main__":
    main()
