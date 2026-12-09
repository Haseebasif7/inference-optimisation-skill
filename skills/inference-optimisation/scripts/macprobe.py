#!/usr/bin/env python3
"""Apple Silicon machine probe: the machine profile, per-process memory, and one-line system samples.
Standard library only (system Python 3.9 is enough). Imported by bench.py; also a CLI.

  python3 macprobe.py inventory [--json]   # machine profile (readable summary, or JSON only)
  python3 macprobe.py mem PID              # physical footprint in bytes, summed over PID's process group
  python3 macprobe.py sample               # one JSON line of system state (memory, swap, pressure, disk, temps)

Footprint (phys_footprint) includes Metal/GPU allocations, which `ps` RSS misses. File-backed mmap pages
(e.g. an mmap'd GGUF) are clean and do NOT count; for SSD-streamed models watch the system-level numbers
(swap growth, pressure, vm_stat) instead.

Optional tools degrade, never crash: macmon (temperatures, GPU activity, fans) and MLX (via hwmeasure.py).
Intel Macs are not supported: the probe exits with a message.
"""
import ctypes, json, os, re, subprocess, sys, time

GIB = 2 ** 30


def run(cmd, timeout=15, stderr=False):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout + (r.stderr if stderr else "")
    except Exception:
        return ""


def sysctl(name):
    return run(["/usr/sbin/sysctl", "-n", name]).strip()


def _int(s, default=0):
    try:
        return int(str(s).strip())
    except Exception:
        return default


def require_apple_silicon():
    if sys.platform != "darwin":
        sys.exit("macprobe: this skill targets macOS on Apple Silicon only.")
    brand = sysctl("machdep.cpu.brand_string")
    if sysctl("hw.optional.arm64") != "1" or not brand.startswith("Apple"):
        sys.exit("macprobe: Intel Macs are not supported (no unified-memory Metal GPU budget). "
                 "Detected CPU: %s" % (brand or "unknown"))
    if sysctl("sysctl.proc_translated") == "1":
        print("macprobe: warning: running under Rosetta; use the native arm64 python3", file=sys.stderr)


def chip():
    brand = sysctl("machdep.cpu.brand_string")
    tier = "base"
    for t in ("Ultra", "Max", "Pro"):
        if brand.endswith(" " + t):
            tier = t
            break
    hw = run(["system_profiler", "SPHardwareDataType"], timeout=20)
    model_name = (re.search(r"Model Name:\s*(.+)", hw) or [None, ""])[1].strip()
    return {"chip": brand, "tier": tier,
            "p_cores": _int(sysctl("hw.perflevel0.physicalcpu")),
            "e_cores": _int(sysctl("hw.perflevel1.physicalcpu")),
            "gpu_cores": gpu_cores(),
            "ram_gb": round(_int(sysctl("hw.memsize")) / GIB, 1),
            "ram_bytes": _int(sysctl("hw.memsize")),
            "macos": run(["sw_vers", "-productVersion"]).strip(),
            "macos_build": run(["sw_vers", "-buildVersion"]).strip(),
            "model_name": model_name, "mac_model": sysctl("hw.model")}


def gpu_cores():
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', run(["ioreg", "-rc", "AGXAccelerator", "-d1"]))
    if m:
        return int(m.group(1))
    m = re.search(r"Total Number of Cores:\s*(\d+)", run(["system_profiler", "SPDisplaysDataType"], timeout=30))
    return int(m.group(1)) if m else None


def wired_limit_mb():
    return _int(sysctl("iogpu.wired_limit_mb"), 0)


def gpu_budget(ram_bytes, wired_mb):
    if wired_mb > 0:
        return wired_mb, "wired_limit"
    ram_mb = ram_bytes / 2 ** 20
    frac = 2.0 / 3 if ram_bytes <= 36 * GIB else 0.75
    return int(ram_mb * frac), "macos_default_estimate"


def swap():
    s = sysctl("vm.swapusage")

    def val(key):
        m = re.search(key + r"\s*=\s*([\d.]+)([KMGT])", s)
        if not m:
            return 0
        return int(float(m.group(1)) * {"K": 2 ** 10, "M": 2 ** 20, "G": 2 ** 30, "T": 2 ** 40}[m.group(2)])
    return val("total"), val("used")


def pressure():
    return _int(sysctl("kern.memorystatus_vm_pressure_level"), 0)


PRESSURE_NAMES = {0: "unknown", 1: "normal", 2: "warn", 4: "critical"}


def vmstat():
    out = run(["vm_stat"])
    m = re.search(r"page size of (\d+) bytes", out)
    page = int(m.group(1)) if m else _int(sysctl("hw.pagesize"), 16384)
    keys = {"Pages free": "free", "Pages active": "active", "Pages inactive": "inactive",
            "Pages speculative": "speculative", "Pages wired down": "wired", "Pages purgeable": "purgeable",
            "Pages occupied by compressor": "compressed", "File-backed pages": "file_backed"}
    res = {}
    for line in out.splitlines():
        k, _, v = line.partition(":")
        if k.strip() in keys:
            res[keys[k.strip()]] = _int(v.strip().rstrip("."), 0) * page
    return res


def available_bytes(v=None):
    v = v or vmstat()
    return sum(v.get(k, 0) for k in ("free", "inactive", "speculative", "purgeable"))


VM_PROCS = ("com.apple.Virtualization.VirtualMachine", "qemu-system", "VBoxHeadless", "prl_vm_app",
            "vmware-vmx", "UTM")


def vms():
    rows = []
    for line in run(["ps", "-Ao", "pid=,comm="]).splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and any(k in parts[1] for k in VM_PROCS):
            pid = _int(parts[0])
            fp = footprint_bytes(pid)
            rows.append({"pid": pid, "command": os.path.basename(parts[1]),
                         "footprint_gib": round(fp / 2 ** 30, 2) if fp else None})
    return rows


def disk(path="/"):
    try:
        st = os.statvfs(path)
        return st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize
    except Exception:
        return 0, 0


def power():
    batt = run(["pmset", "-g", "batt"])
    g = run(["pmset", "-g"])
    has_battery = "InternalBattery" in batt
    pct = re.search(r"(\d+)%", batt)
    lp = re.search(r"^\s*lowpowermode\s+(\d)", g, re.M)
    pm = re.search(r"^\s*powermode\s+(\d)", g, re.M)
    low = bool((lp and lp.group(1) == "1") or (pm and pm.group(1) == "1"))
    on_ac = (not has_battery) or ("AC Power" in batt) or not batt
    return {"on_ac": on_ac, "has_battery": has_battery,
            "battery_pct": int(pct.group(1)) if (pct and has_battery) else None, "low_power": low}


def have(tool):
    for d in os.environ.get("PATH", "").split(os.pathsep) + ["/opt/homebrew/bin", "/usr/local/bin"]:
        p = os.path.join(d, tool)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def macmon_sample(soc=False):
    exe = have("macmon")
    if not exe:
        return None
    out = run([exe, "pipe", "-s", "1", "-i", "500"] + (["--soc-info"] if soc else []), timeout=20)
    for line in out.splitlines():
        try:
            return json.loads(line)
        except Exception:
            continue
    return None


def temps(sample=None):
    s = sample if sample is not None else macmon_sample()
    if not s:
        return None
    t = s.get("temp") or {}
    r = lambda v, n=1: round(v, n) if isinstance(v, (int, float)) else None
    c = lambda v: r(v) if isinstance(v, (int, float)) and v >= 10 else None
    return {"gpu_temp_c": c(t.get("gpu_temp_avg")), "cpu_temp_c": c(t.get("cpu_temp_avg")),
            "gpu_active_ratio": r(s.get("gpu_active_ratio"), 3), "gpu_power_w": r(s.get("gpu_power"), 2),
            "fans": s.get("fans")}


def fans_present(model_name, sample=None):
    if sample and isinstance(sample.get("fans"), list) and sample["fans"]:
        return True, "macmon"
    if "MacBook Air" in (model_name or ""):
        return False, "model_name"
    return True, "model_name"


class _RusageV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups",
        "ri_child_interrupt_wkups", "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
        "ri_diskio_byteswritten")] + [("_pad%d" % i, ctypes.c_uint64) for i in range(17)]


_libproc = None


def rusage(pid):
    global _libproc
    try:
        if _libproc is None:
            _libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        r = _RusageV4()
        if _libproc.proc_pid_rusage(int(pid), 4, ctypes.byref(r)) != 0:
            return None
        return int(r.ri_phys_footprint), int(r.ri_diskio_bytesread)
    except Exception:
        return None


def _footprint_tool(pid):
    out = run(["footprint", "-f", "bytes", "--noCategories", "-p", str(pid)], timeout=30)
    m = re.search(r"Footprint:\s*(\d+)\s*B", out)
    return int(m.group(1)) if m else 0


def group_pids(pid):
    try:
        pgid = os.getpgid(int(pid))
    except Exception:
        return []
    pids = []
    for line in run(["ps", "-Ao", "pid=,pgid="]).splitlines():
        parts = line.split()
        if len(parts) == 2 and _int(parts[1], -1) == pgid:
            pids.append(int(parts[0]))
    return pids or [int(pid)]


def footprint_bytes(pid):
    total = 0
    for p in group_pids(pid):
        r = rusage(p)
        total += r[0] if r else _footprint_tool(p)
    return total


def diskread_bytes(pid):
    total, ok = 0, False
    for p in group_pids(pid):
        r = rusage(p)
        if r:
            total += r[1]
            ok = True
    return total if ok else None


def system_disk_read_bytes():
    out = run(["ioreg", "-c", "IOBlockStorageDriver", "-r", "-w0"])
    vals = re.findall(r'"Bytes \(Read\)"=(\d+)', out or "")
    return sum(int(v) for v in vals) if vals else None


def top_mem(n=8):
    rows = []
    for line in run(["ps", "-Ao", "rss=,pid=,comm=", "-m"]).splitlines()[:n]:
        parts = line.split(None, 2)
        if len(parts) == 3:
            rows.append({"pid": _int(parts[1]), "rss_gb": round(_int(parts[0]) * 1024 / 1e9, 2),
                         "command": os.path.basename(parts[2])})
    return rows


def engines():
    found = {}
    for name, cmd in (("llama-server", ["--version"]), ("omlx", ["--version"]), ("kapitsa", ["--version"]),
                      ("mlx_lm.server", None), ("macmon", ["--version"])):
        exe = have(name)
        if not exe:
            found[name] = None
            continue
        if cmd is None:
            found[name] = exe
            continue
        out = run([exe] + cmd, timeout=15, stderr=True)
        line = [l for l in out.splitlines() if l.strip()]
        ver = next((l for l in line if "version" in l.lower()), line[0] if line else "")
        found[name] = ver.strip()[:120] or exe
    py = have("python3")
    if py:
        v = run([py, "-c", "import importlib.util as u,sys;"
                 "[print(m, __import__(m).__version__ if hasattr(__import__(m),'__version__') else '?') "
                 "for m in ('mlx','mlx_lm') if u.find_spec(m)]"], timeout=30)
        for line in v.splitlines():
            k, _, val = line.partition(" ")
            found["python:" + k] = val
    return found


def profile(with_engines=True):
    require_apple_silicon()
    c = chip()
    wired = wired_limit_mb()
    budget_mb, src = gpu_budget(c["ram_bytes"], wired)
    st, su = swap()
    dt, df = disk("/")
    mm = macmon_sample(soc=True)
    fans, fans_src = fans_present(c["model_name"], mm)
    if not c["gpu_cores"] and mm:
        c["gpu_cores"] = (mm.get("soc") or {}).get("gpu_cores")
    p = dict(c)
    p.update({"wired_limit_mb": wired, "gpu_budget_mb": budget_mb, "gpu_budget_gb": round(budget_mb * 2 ** 20 / 1e9, 2),
              "gpu_budget_source": src,
              "swap_total_gb": round(st / 1e9, 2), "swap_used_gb": round(su / 1e9, 2),
              "pressure": pressure(), "pressure_name": PRESSURE_NAMES.get(pressure(), "?"),
              "ssd_total_gb": round(dt / 1e9, 1), "ssd_free_gb": round(df / 1e9, 1),
              "fans": fans, "fans_source": fans_src, "macmon": bool(mm)})
    p.update(power())
    t = temps(mm)
    if t:
        p["gpu_temp_c"], p["cpu_temp_c"] = t["gpu_temp_c"], t["cpu_temp_c"]
        p["gpu_active_ratio"] = t["gpu_active_ratio"]
    p["top_memory"] = top_mem()
    if with_engines:
        p["engines"] = engines()
    return p


def machine_summary(p):
    return {"chip": p.get("chip"), "tier": p.get("tier"), "ram_gb": p.get("ram_gb"),
            "gpu_cores": p.get("gpu_cores"), "macos": p.get("macos")}


def derived_limits(p, model_gb=None, fits=True):
    ram_gib = (p.get("ram_bytes") or 16 * GIB) / GIB
    budget_gib = (p.get("gpu_budget_mb") or ram_gib * 1024 * 2 / 3) / 1024
    floor = max(5.0, min(50.0, ram_gib))
    if model_gb and not fits:
        floor = max(floor, min(50.0, float(model_gb)))
    return {"cap_gib": round(budget_gib + max(1.0, 0.1 * ram_gib), 1),
            "swap_growth_gib": round(max(1.0, 0.25 * ram_gib) if fits else max(2.0, 0.5 * ram_gib), 1),
            "pressure_critical_s": 30, "min_free_disk_gib": round(floor, 1), "interval_s": 2}


def sample():
    st, su = swap()
    _, df = disk("/")
    s = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "vm": vmstat(), "swap_used_b": su, "swap_total_b": st,
         "pressure": pressure(), "wired_limit_mb": wired_limit_mb(), "disk_free_b": df}
    t = temps()
    if t:
        s.update(t)
        s["macmon"] = True
    else:
        s["macmon"] = False
    return s


def _print_summary(p):
    g = lambda k: p.get(k)
    print("Chip        %s (%s tier), %s P + %s E cores, %s GPU cores" % (g("chip"), g("tier"), g("p_cores"),
                                                                       g("e_cores"), g("gpu_cores")))
    print("Machine     %s (%s), macOS %s (%s)" % (g("model_name"), g("mac_model"), g("macos"), g("macos_build")))
    print("Memory      %s GB RAM; wired limit %s MB -> GPU budget %s MB (%s)" % (
        g("ram_gb"), g("wired_limit_mb"), g("gpu_budget_mb"), g("gpu_budget_source")))
    print("Swap        %s / %s GB used; pressure %s (%s)" % (g("swap_used_gb"), g("swap_total_gb"),
                                                           g("pressure"), g("pressure_name")))
    print("SSD         %s GB total, %s GB free" % (g("ssd_total_gb"), g("ssd_free_gb")))
    print("Power       on_ac=%s battery=%s (%s%%) low_power=%s; fans=%s (%s)" % (
        g("on_ac"), g("has_battery"), g("battery_pct"), g("low_power"), g("fans"), g("fans_source")))
    if g("macmon"):
        print("Thermals    GPU %s C, CPU %s C, GPU active %s" % (g("gpu_temp_c"), g("cpu_temp_c"),
                                                             g("gpu_active_ratio")))
    else:
        print("Thermals    macmon not found (brew install macmon): no temperatures, cooldown falls back to sleep")
    print("Top memory  " + "; ".join("%s %s GB" % (r["command"], r["rss_gb"]) for r in g("top_memory") or []))
    print("Engines     " + "; ".join("%s: %s" % (k, v or "not found") for k, v in (g("engines") or {}).items()))
    print()


def main(a):
    if not a or a[0] not in ("inventory", "mem", "sample"):
        sys.exit(__doc__)
    if a[0] == "inventory":
        p = profile()
        if "--json" not in a:
            _print_summary(p)
        print(json.dumps(p, indent=1))
    elif a[0] == "mem":
        if len(a) < 2:
            sys.exit("usage: macprobe.py mem PID")
        print(footprint_bytes(int(a[1])))
    else:
        require_apple_silicon()
        print(json.dumps(sample()))


if __name__ == "__main__":
    main(sys.argv[1:])
