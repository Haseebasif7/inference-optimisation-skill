#!/usr/bin/env python3
"""Measure this Mac's memory bandwidth, matmul throughput and (optionally) SSD read speed for ceiling.py.

  python3 hwmeasure.py [--json] [--ssd-file PATH] [--size-mb N] [--reps N] [--ssd-max-gb N]

With MLX importable (`import mlx.core`, e.g. inside the mlx-lm / oMLX venv's python), it measures the GPU:
  bandwidth: best of --reps timed `a + 0` on a float16 array (bytes read + written / time);
  matmul:    float16 4096^3 and 8192^3, 2 n^3 / time -> peak_tflops (the best one).
Without MLX it falls back to a CPU-side memory copy and says so (`source`: a LOWER bound, not the GPU) and
leaves peak_tflops null.
--ssd-file times a sequential read of an existing file (e.g. the model file) with the page cache bypassed
(F_NOCACHE) after `sudo -n purge` if allowed; `ssd_cold` says whether purge ran.

JSON keys are the ones ceiling.py reads: bandwidth_gbs, peak_tflops, ssd_gbs (+ source, notes, machine). Merge
them into your model JSON, or pass this output with `ceiling.py MODEL.json --hw HW.json`.
Run it on an idle machine (no server, no other GPU job), on AC power, after a cooldown.
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import macprobe


def mlx_measure(size_mb, reps, notes):
    try:
        import mlx.core as mx
    except Exception as e:
        notes.append("MLX not importable (%s): run with the python of an MLX venv for GPU numbers" % type(e).__name__)
        return None
    res = {}
    n = int(size_mb * 2 ** 20 / 2)
    a = mx.ones((n,), dtype=mx.float16)
    mx.eval(a)
    best = None
    for i in range(reps + 1):
        t = time.perf_counter()
        b = a + 0
        mx.eval(b)
        dt = time.perf_counter() - t
        if i > 0:
            best = dt if best is None else min(best, dt)
        del b
    res["bandwidth_gbs"] = round(2 * a.nbytes / best / 1e9, 1)
    del a
    tf = {}
    for k in (4096, 8192):
        x = mx.random.normal((k, k)).astype(mx.float16)
        y = mx.random.normal((k, k)).astype(mx.float16)
        mx.eval(x, y)
        mx.eval(x @ y)
        bt = None
        for _ in range(max(2, reps // 2)):
            t = time.perf_counter()
            mx.eval(x @ y)
            dt = time.perf_counter() - t
            bt = dt if bt is None else min(bt, dt)
        tf[str(k)] = round(2 * k ** 3 / bt / 1e12, 2)
        del x, y
    res["matmul_tflops"] = tf
    res["peak_tflops"] = max(tf.values())
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        ws = info.get("max_recommended_working_set_size")
        if ws:
            res["mlx_recommended_working_set_gb"] = round(ws / 1e9, 2)
    except Exception:
        pass
    res["source"] = "mlx_gpu (mlx %s)" % getattr(mx, "__version__", "?")
    return res


def cpu_copy(size_mb, reps):
    a = bytearray(int(size_mb * 2 ** 20))
    b = bytearray(len(a))
    best = None
    for i in range(reps + 1):
        t = time.perf_counter()
        b[:] = a
        dt = time.perf_counter() - t
        if i > 0:
            best = dt if best is None else min(best, dt)
    return {"bandwidth_gbs": round(2 * len(a) / best / 1e9, 1), "peak_tflops": None,
            "source": "cpu_copy (single-threaded CPU memcpy: a LOWER bound, not the GPU's bandwidth)"}


def ssd_read(path, max_gb, notes):
    if not os.path.isfile(path):
        notes.append("ssd-file not found: %s" % path)
        return None
    cold = False
    try:
        import subprocess
        cold = subprocess.run(["sudo", "-n", "/usr/sbin/purge"], capture_output=True, timeout=120).returncode == 0
    except Exception:
        pass
    if not cold:
        notes.append("sudo -n purge unavailable: F_NOCACHE read only; pages already cached may inflate ssd_gbs")
    limit = int(max_gb * 1e9)
    fd = os.open(path, os.O_RDONLY)
    try:
        import fcntl
        fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
    except Exception:
        notes.append("F_NOCACHE not set")
    total, chunk = 0, 8 * 2 ** 20
    t = time.perf_counter()
    try:
        while total < limit:
            buf = os.read(fd, chunk)
            if not buf:
                break
            total += len(buf)
    finally:
        os.close(fd)
    dt = time.perf_counter() - t
    return {"ssd_gbs": round(total / dt / 1e9, 2), "ssd_read_gb": round(total / 1e9, 2), "ssd_cold": cold}


def main(a):
    if "-h" in a or "--help" in a:
        sys.exit(__doc__)
    macprobe.require_apple_silicon()
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    ram = int(macprobe.sysctl("hw.memsize") or 0)
    size_mb = min(float(opt("--size-mb", 1024)), ram / 8 / 2 ** 20 if ram else 1024)
    reps = int(opt("--reps", 5))
    notes = []
    p = macprobe.machine_summary(macprobe.chip())
    res = mlx_measure(size_mb, reps, notes) or cpu_copy(size_mb, reps)
    if opt("--ssd-file"):
        s = ssd_read(opt("--ssd-file"), float(opt("--ssd-max-gb", 8)), notes)
        if s:
            res.update(s)
    res.setdefault("ssd_gbs", None)
    res.update({"machine": p, "notes": notes, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if "--json" not in a:
        print("machine   %s (%s), %s GPU cores, %s GB" % (p["chip"], p["tier"], p["gpu_cores"], p["ram_gb"]))
        print("bandwidth %s GB/s  [%s]" % (res["bandwidth_gbs"], res["source"]))
        print("matmul    %s TFLOPS peak %s" % (res.get("matmul_tflops"), res["peak_tflops"]))
        print("ssd       %s GB/s" % res["ssd_gbs"])
        for n in notes:
            print("note:", n)
        print()
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
