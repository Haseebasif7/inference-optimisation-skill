#!/usr/bin/env python3
"""Theoretical ceilings for decode / prefill / KV / fit from a small JSON of measured hardware and model sizes.

  python3 ceiling.py model.json [--hw hw.json]      # --hw merges hwmeasure.py --json output (it wins)

Hardware keys (measure them: `hwmeasure.py --json`; spec-sheet values overstate bandwidth):
  bandwidth_gbs, peak_tflops, mfu (default 0.5), ssd_gbs (optional, SSD read GB/s)
Model keys (GB = 1e9 bytes, as READ PER TOKEN; not the file size: e.g. the input embedding table is a lookup,
not a full read):
  dense_gb (non-expert weights read per token, excl. lm_head), experts_gb (all routed experts; 0 for dense),
  top_k, n_experts, lm_head_gb, active_params_b, attn_layers, attn_heads, head_dim, kv_bytes_per_token,
  draft_layer_gb, draft_head_gb, kv_per_verify_row, extra_flops_per_token,
  spec [{drafts, accept}], contexts [...], concurrency [...]
Fit and SSD streaming (all optional):
  gpu_budget_gb    GPU budget (macprobe.py inventory: gpu_budget_mb / 1024)
  ram_gb           physical RAM, for the "fits with a higher wired limit" regime
  weights_gb       resident weights (default file_gb, else dense+experts+lm_head+embed_gb)
  file_gb          model file size on disk
  runtime_gb       engine/runtime overhead (default 1.0)
  os_reserve_gb    memory to leave macOS when raising the wired limit (default max(3, 0.2 x RAM))
  resident_gb      bytes per token served from memory when streaming (default: dense + lm_head + cached experts)
  expert_cache_hit share of active expert bytes found in memory (default 0.5 when streaming)
  prefill_chunk_tokens  tokens per prefill chunk for the SSD prefill ceiling (engines re-read experts per chunk)
Keys starting with "_" are comments. Dense models: experts_gb 0. draft_head_gb is the draft LM head per draft step.
"""
import json, sys


def g(m, k, d=0.0):
    v = m.get(k)
    return d if v is None else v


def decode_ceiling(m, drafts, accept, ctx=0, n=1):
    union = 1 - (1 - m["top_k"] / m["n_experts"]) ** ((drafts + 1) * n) if g(m, "experts_gb") else 0
    verify = g(m, "dense_gb") + g(m, "lm_head_gb") + g(m, "experts_gb") * union
    verify += n * g(m, "kv_bytes_per_token") * ctx / 1e9 * (drafts + 1 if m.get("kv_per_verify_row") else 1)
    draft = drafts * n * (g(m, "draft_layer_gb") + g(m, "draft_head_gb", g(m, "lm_head_gb")))
    return m["bandwidth_gbs"] / ((verify + draft) / (accept * n)) * n


def prefill_ceiling(m, L):
    linear = 2 * m["active_params_b"] * 1e9
    attn = 4 * g(m, "attn_layers") * g(m, "attn_heads") * g(m, "head_dim") * (L / 2)
    return g(m, "mfu", 0.5) * m["peak_tflops"] * 1e12 / (linear + attn + g(m, "extra_flops_per_token"))


def kv_gb(m, ctx):
    return g(m, "kv_bytes_per_token") * ctx / 1e9


def weights_gb(m):
    if m.get("weights_gb") is not None:
        return m["weights_gb"]
    if m.get("file_gb") is not None:
        return m["file_gb"]
    return g(m, "dense_gb") + g(m, "experts_gb") + g(m, "lm_head_gb") + g(m, "embed_gb")


def fit(m):
    if m.get("gpu_budget_gb") is None:
        return None
    ctx = max(m.get("contexts", [0]) or [0])
    n = max(m.get("concurrency", [1]) or [1])
    w, kv, rt = weights_gb(m), kv_gb(m, ctx) * n, g(m, "runtime_gb", 1.0)
    need = w + kv + rt
    detail = "weights %.2f + KV %.2f (%dK x %d streams) + runtime %.2f = %.2f GB vs GPU budget %.2f GB" % (
        w, kv, ctx // 1024, n, rt, need, m["gpu_budget_gb"], )
    if need <= m["gpu_budget_gb"]:
        return "fits", need, detail
    ram = m.get("ram_gb")
    if ram:
        reserve = g(m, "os_reserve_gb", max(3.0, 0.2 * ram))
        if need <= ram - reserve:
            mb = int(min(ram - reserve, need + 1.0) * 1e9 / 2 ** 20)
            return ("fits with a higher wired limit (sudo sysctl iogpu.wired_limit_mb=%d; leaves %.1f GB to macOS)"
                    % (mb, ram - need)), need, detail
    return "needs SSD streaming (or a smaller quant / shorter context / fewer streams)", need, detail


def ssd_decode(m, hit):
    active_experts = g(m, "experts_gb") * g(m, "top_k") / max(g(m, "n_experts", 1), 1)
    resident = m.get("resident_gb")
    if resident is None:
        resident = g(m, "dense_gb") + g(m, "lm_head_gb") + active_experts * hit
        missed = active_experts * (1 - hit)
    else:
        missed = max(0.0, g(m, "dense_gb") + g(m, "lm_head_gb") + active_experts - resident)
    return 1.0 / (resident / m["bandwidth_gbs"] + missed / m["ssd_gbs"]), resident, missed


def main(path, hw=None):
    m = {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}
    if hw:
        m.update({k: v for k, v in json.load(open(hw)).items()
                  if k in ("bandwidth_gbs", "peak_tflops", "ssd_gbs", "mfu") and v is not None})
    print("bandwidth %s GB/s, peak %s TFLOPS, MFU %s%s" % (m["bandwidth_gbs"], m.get("peak_tflops"), g(m, "mfu", 0.5),
          ", SSD %s GB/s" % m["ssd_gbs"] if m.get("ssd_gbs") else ""))
    contexts = m.get("contexts", [0]) or [0]
    for n in m.get("concurrency", [1]):
        print("\nDecode ceiling, all weights in memory, concurrency %d (aggregate tok/s):" % n)
        print("  drafts accept" + "".join("%8dK" % (c // 1024) for c in contexts))
        for s in m.get("spec", [{"drafts": 0, "accept": 1.0}]):
            row = "".join("%9.1f" % decode_ceiling(m, s["drafts"], s["accept"], c, n) for c in contexts)
            print("  %6s %6s%s" % (s["drafts"], s["accept"], row))
    comp = {}
    if m.get("peak_tflops") and m.get("active_params_b"):
        print("\nPrefill ceiling, compute (tok/s, practical):")
        for L in contexts:
            comp[L] = prefill_ceiling(m, L)
            print("  %4dK %8.0f" % (L // 1024, comp[L]))
    f = fit(m)
    if f:
        print("\nFits? %s\n  %s" % (f[0], f[2]))
    streaming = bool(f and f[0].startswith("needs SSD"))
    if m.get("ssd_gbs") and (streaming or m.get("resident_gb") is not None or m.get("expert_cache_hit") is not None):
        print("\nSSD-streaming decode ceiling (one stream): 1 / (resident/mem_bw + missed/ssd_bw)")
        if m.get("resident_gb") is not None:
            t, r, x = ssd_decode(m, 0)
            print("  resident %.2f GB, missed %.2f GB per token -> %.1f tok/s" % (r, x, t))
        else:
            hits = sorted(set([g(m, "expert_cache_hit", 0.5), 0.5, 0.8, 0.95]))
            for h in hits:
                t, r, x = ssd_decode(m, h)
                print("  expert cache hit %.2f: resident %.2f GB, missed %.3f GB per token -> %6.1f tok/s%s" % (
                    h, r, x, t, "  (config)" if h == m.get("expert_cache_hit") else ""))
        if m.get("file_gb") and m.get("prefill_chunk_tokens"):
            sp = m["prefill_chunk_tokens"] * m["ssd_gbs"] / m["file_gb"]
            print("\nSSD-streaming prefill ceiling: chunk %d x %.2f GB/s / %.2f GB file = %.0f tok/s"
                  " (if every chunk re-reads the experts)" % (m["prefill_chunk_tokens"], m["ssd_gbs"], m["file_gb"], sp))
            for L in comp:
                print("  %4dK  min(compute %.0f, SSD %.0f) = %.0f tok/s" % (L // 1024, comp[L], sp, min(comp[L], sp)))
    if m.get("kv_bytes_per_token"):
        ctx = max(contexts)
        n = max(m.get("concurrency", [1]) or [1])
        print("\nKV: %.2f GB per %dK-token stream; %.2f GB for %d streams" % (kv_gb(m, ctx), ctx // 1024,
                                                                         kv_gb(m, ctx) * n, n))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    main(a[0], a[a.index("--hw") + 1] if "--hw" in a else None)
