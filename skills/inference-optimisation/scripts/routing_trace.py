#!/usr/bin/env python3
"""MoE routing trace: which experts fire, how concentrated, how much they repeat, and what an expert cache
would hit. The data behind expert placement, prefetching and cache-aware ideas (references/discovery.md).

  # capture (needs a Python with mlx-lm; any mlx-lm model whose MoE layers use SwitchGLU/SwitchMLP)
  PY_WITH_MLX routing_trace.py capture-mlx MODEL_DIR_OR_HF_ID --prompts prompts.txt [--tokens 256] > trace.jsonl
  # analyze (standard library; system python3 is fine)
  python3 routing_trace.py analyze trace.jsonl [--expert-mb MB] [--cache-frac 0.125,0.25,0.5] [--json]

prompts.txt: one prompt per line, or blocks separated by a line containing only "---". Use prompts from the
real workload (agent turns, code, chat): routing depends on content, so a trace from the wrong workload gives
the wrong hot set. Decoding is greedy.

Trace format (JSONL), so traces from other engines (a patched llama.cpp, PolyStrata, ...) can be analyzed too:
  {"type": "meta", "n_experts": E, "top_k": K, "layers": [moe layer ids], "model": "..."}
  {"type": "tok", "prompt": P, "pos": T, "layer": L, "experts": [e1, ..., eK]}       one per MoE layer per decode token
  {"type": "prefill", "prompt": P, "layer": L, "tokens": N, "counts": {"e": c, ...}}  per MoE layer per prompt

Analysis (decode tokens only, per layer, then averaged over layers):
  concentration  share of expert activations covered by the hottest 10% / 25% / 50% of experts
  reuse          share of token t's experts that token t-1 also used, and that any of the last 8 tokens used
  cache sims     hit rate for a per-layer cache of C experts: LRU, LFU (online counts) and STATIC (hot set
                 chosen from the first half of the prompts, scored on the second half: an honest held-out
                 number). Use the hit rate as expert_cache_hit in ceiling.py.
  stability      Jaccard of the hottest-25% sets between prompts (does one pinned set serve every workload?)
  prefill->decode  share of decode activations whose expert was in the prompt's own top-25% prefill set
                 (can the prompt predict what decode will need, e.g. for prefetching?)
These are measurements, not recommendations: decide what they mean for your engine (discovery.md).
"""
import json, re, sys
from collections import Counter, OrderedDict, defaultdict


def load_prompts(path):
    text = open(path).read()
    if re.search(r"^---\s*$", text, re.M):
        parts = re.split(r"^---\s*$", text, flags=re.M)
    else:
        parts = text.splitlines()
    return [p.strip() for p in parts if p.strip()]


def capture(model, prompt_ids, max_new, eos_ids=(), out=sys.stdout, model_name=""):
    import mlx.core as mx
    from mlx_lm.models import switch_layers as sl
    from mlx_lm.models.cache import make_prompt_cache

    classes = tuple(c for c in (getattr(sl, "SwitchGLU", None), getattr(sl, "SwitchMLP", None)) if c)
    layer_of = {}
    for name, mod in model.named_modules():
        if isinstance(mod, classes):
            m = re.search(r"layers\.(\d+)", name)
            layer_of[id(mod)] = int(m.group(1)) if m else len(layer_of)
    if not layer_of:
        sys.exit("no SwitchGLU/SwitchMLP modules found: this model is dense, or its MoE uses another class. "
                 "Hook its router by hand and write the same trace format.")
    args = getattr(model, "args", None)
    n_exp = None
    for k in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
        n_exp = n_exp or getattr(args, k, None)
    top_k = None
    for k in ("num_experts_per_tok", "moe_top_k", "top_k", "num_experts_per_token"):
        top_k = top_k or getattr(args, k, None)

    state = {"prompt": 0, "pos": 0, "prefill": None, "seen_max": -1, "k": None}

    def record(mod, indices):
        layer = layer_of.get(id(mod))
        if layer is None:
            return
        idx = indices.tolist()
        rows = [r for b in idx for r in (b if isinstance(b[0], list) else [b])]
        state["k"] = len(rows[0]) if rows else state["k"]
        for r in rows:
            state["seen_max"] = max(state["seen_max"], max(r))
        if state["prefill"] is not None:
            c = state["prefill"].setdefault(layer, Counter())
            for r in rows:
                c.update(r)
            state.setdefault("prefill_tokens", {})[layer] = len(rows)
        else:
            for r in rows:
                out.write(json.dumps({"type": "tok", "prompt": state["prompt"], "pos": state["pos"],
                                      "layer": layer, "experts": sorted(r)}) + "\n")

    originals = {}
    for cls in classes:
        originals[cls] = cls.__call__

        def make(orig):
            def call(self, x, indices, *a, **kw):
                record(self, indices)
                return orig(self, x, indices, *a, **kw)
            return call
        cls.__call__ = make(originals[cls])

    out.write(json.dumps({"type": "meta", "n_experts": n_exp, "top_k": top_k, "model": model_name,
                          "layers": sorted(set(layer_of.values()))}) + "\n")
    try:
        for p, ids in enumerate(prompt_ids):
            state.update(prompt=p, pos=0, prefill={}, prefill_tokens={})
            cache = make_prompt_cache(model)
            logits = model(mx.array([ids]), cache=cache)
            for layer, c in state["prefill"].items():
                out.write(json.dumps({"type": "prefill", "prompt": p, "layer": layer,
                                      "tokens": state["prefill_tokens"].get(layer, 0),
                                      "counts": {str(e): n for e, n in c.items()}}) + "\n")
            state["prefill"] = None
            tok = mx.argmax(logits[:, -1, :], axis=-1)
            for i in range(max_new):
                if int(tok.item()) in eos_ids:
                    break
                state["pos"] = i
                logits = model(tok[:, None], cache=cache)
                tok = mx.argmax(logits[:, -1, :], axis=-1)
            out.flush()
            sys.stderr.write("prompt %d: %d prompt tokens, %d decode tokens traced\n" % (p, len(ids), state["pos"] + 1))
    finally:
        for cls, o in originals.items():
            cls.__call__ = o
    if n_exp is None:
        sys.stderr.write("n_experts not found in model args; analyze will use max index + 1 = %d\n" % (state["seen_max"] + 1))


def capture_main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    model_id = argv[0]
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    prompts = load_prompts(opt("--prompts") or sys.exit("--prompts FILE is required"))
    from mlx_lm import load
    model, tok = load(model_id)
    ids = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            ids.append(tok.apply_chat_template(msgs, add_generation_prompt=True))
        except Exception:
            ids.append(tok.encode(p))
    eos = set(getattr(tok, "eos_token_ids", None) or [getattr(tok, "eos_token_id", -1)])
    capture(model, ids, int(opt("--tokens", 256)), eos_ids=eos, model_name=model_id)


def read_trace(path):
    meta, toks, prefill = {}, defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        ev = json.loads(line)
        t = ev.get("type")
        if t == "meta":
            meta = ev
        elif t == "tok":
            toks[ev["prompt"]][ev["layer"]].append((ev["pos"], tuple(ev["experts"])))
        elif t == "prefill":
            prefill[ev["prompt"]][ev["layer"]] = Counter({int(k): v for k, v in ev["counts"].items()})
    seqs = {p: {l: [e for _, e in sorted(v)] for l, v in layers.items()} for p, layers in toks.items()}
    return meta, seqs, prefill


def top_set(counter, n):
    return set(e for e, _ in counter.most_common(n))


def sim_cache(seq, cap, policy, static=None):
    hits = total = 0
    if policy == "static":
        for s in seq:
            hits += sum(1 for e in s if e in static); total += len(s)
        return hits, total
    lru, freq = OrderedDict(), Counter()
    for s in seq:
        for e in s:
            total += 1
            if e in lru:
                hits += 1
                lru.move_to_end(e)
        for e in s:
            freq[e] += 1
            if e not in lru:
                if len(lru) >= cap:
                    if policy == "lru":
                        lru.popitem(last=False)
                    else:
                        victim = min(lru, key=lambda x: (freq[x], x))
                        del lru[victim]
                lru[e] = True
            else:
                lru.move_to_end(e)
    return hits, total


def analyze(path, expert_mb=None, fracs=(0.125, 0.25, 0.5)):
    meta, seqs, prefill = read_trace(path)
    if not seqs:
        sys.exit("no decode tokens in the trace")
    prompts = sorted(seqs)
    layers = sorted({l for p in prompts for l in seqs[p]})
    seen = max(e for p in prompts for l in seqs[p] for s in seqs[p][l] for e in s)
    E = meta.get("n_experts") or seen + 1
    K = meta.get("top_k") or len(next(iter(seqs[prompts[0]].values()))[0])
    n_tok = sum(len(seqs[p][layers[0]]) for p in prompts if layers[0] in seqs[p])
    res = {"trace": path, "n_experts": E, "top_k": K, "moe_layers": len(layers), "prompts": len(prompts),
           "decode_tokens": n_tok, "uniform_hit_rate_at": {}}
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None

    conc = {f: [] for f in (0.10, 0.25, 0.50)}
    per_layer_c25 = {}
    for l in layers:
        c = Counter(e for p in prompts for s in seqs[p].get(l, []) for e in s)
        tot = sum(c.values())
        for f in conc:
            conc[f].append(sum(n for _, n in c.most_common(max(1, int(round(E * f))))) / tot)
        per_layer_c25[l] = conc[0.25][-1]
    res["concentration"] = {"top10pct": mean(conc[0.10]), "top25pct": mean(conc[0.25]), "top50pct": mean(conc[0.50]),
                            "uniform_top25pct": 0.25,
                            "least_concentrated_layers": sorted(per_layer_c25, key=per_layer_c25.get)[:min(3, len(layers) // 2)],
                            "most_concentrated_layers": sorted(per_layer_c25, key=per_layer_c25.get)[-min(3, len(layers) // 2):]}
    r1, r8 = [], []
    for p in prompts:
        for l in layers:
            seq = seqs[p].get(l, [])
            for t in range(1, len(seq)):
                cur = set(seq[t])
                r1.append(len(cur & set(seq[t - 1])) / len(cur))
                win = set(e for s in seq[max(0, t - 8):t] for e in s)
                r8.append(len(cur & win) / len(cur))
    res["reuse"] = {"prev_token": mean(r1), "last_8_tokens": mean(r8), "uniform_prev_token": round(K / E, 4)}

    calib = prompts[:max(1, len(prompts) // 2)] if len(prompts) > 1 else prompts
    test = prompts[len(calib):] if len(prompts) > 1 else prompts
    held_out = len(prompts) > 1
    sims = []
    for f in fracs:
        cap = max(K, int(round(E * f)))
        row = {"cache_frac": f, "experts_per_layer": cap}
        for pol in ("lru", "lfu", "static"):
            h = t = 0
            for l in layers:
                if pol == "static":
                    cnt = Counter(e for p in calib for s in seqs[p].get(l, []) for e in s)
                    if not held_out:
                        seq = seqs[test[0]].get(l, [])
                        cnt = Counter(e for s in seq[:len(seq) // 2] for e in s)
                        hh, tt = sim_cache(seq[len(seq) // 2:], cap, "static", top_set(cnt, cap))
                    else:
                        hh = tt = 0
                        for p in test:
                            a, b = sim_cache(seqs[p].get(l, []), cap, "static", top_set(cnt, cap))
                            hh += a; tt += b
                else:
                    hh = tt = 0
                    for p in prompts:
                        a, b = sim_cache(seqs[p].get(l, []), cap, pol)
                        hh += a; tt += b
                h += hh; t += tt
            row[pol] = round(h / t, 4) if t else None
        row["uniform"] = round(cap / E, 4)
        if expert_mb:
            row["cache_gb"] = round(cap * len(layers) * expert_mb / 1000, 2)
        sims.append(row)
    res["cache_sims"] = sims
    res["static_held_out"] = held_out

    if len(prompts) > 1:
        js = []
        n25 = max(1, int(round(E * 0.25)))
        for l in layers:
            sets = [top_set(Counter(e for s in seqs[p].get(l, []) for e in s), n25) for p in prompts]
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    u = sets[i] | sets[j]
                    js.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
        res["hot_set_jaccard_between_prompts"] = mean(js)
    if prefill:
        hits, tot = 0, 0
        n25 = max(1, int(round(E * 0.25)))
        for p in prompts:
            for l in layers:
                pc = prefill.get(p, {}).get(l)
                if not pc:
                    continue
                hot = top_set(pc, n25)
                for s in seqs[p].get(l, []):
                    hits += sum(1 for e in s if e in hot); tot += len(s)
        res["prefill_top25_predicts_decode"] = round(hits / tot, 4) if tot else None
    return res


def show(r):
    print("trace %s: %d MoE layers, %d experts, top-%d, %d prompts, %d decode tokens"
          % (r["trace"], r["moe_layers"], r["n_experts"], r["top_k"], r["prompts"], r["decode_tokens"]))
    c = r["concentration"]
    print("concentration  hottest 10%%/25%%/50%% of experts take %.0f%% / %.0f%% / %.0f%% of activations (uniform: 10/25/50)"
          % (100 * c["top10pct"], 100 * c["top25pct"], 100 * c["top50pct"]))
    print("               least concentrated layers %s, most %s" % (c["least_concentrated_layers"], c["most_concentrated_layers"]))
    u = r["reuse"]
    print("reuse          %.0f%% of a token's experts were used by the previous token (uniform %.0f%%), %.0f%% by one of the last 8"
          % (100 * u["prev_token"], 100 * u["uniform_prev_token"], 100 * u["last_8_tokens"]))
    print("cache sims     per-layer cache, hit rate (share of expert activations found resident)%s"
          % ("" if r["static_held_out"] else "  [one prompt: STATIC scored on its own second half]"))
    print("               %-10s %-8s %-7s %-7s %-7s %-7s %s" % ("cache", "experts", "LRU", "LFU", "STATIC", "uniform", "cache GB"))
    for s in r["cache_sims"]:
        f = lambda v: "%.0f%%" % (100 * v) if v is not None else "-"
        print("               %-10s %-8d %-7s %-7s %-7s %-7s %s" % ("%.1f%%" % (100 * s["cache_frac"]), s["experts_per_layer"],
              f(s["lru"]), f(s["lfu"]), f(s["static"]), f(s["uniform"]), s.get("cache_gb", "-")))
    if "hot_set_jaccard_between_prompts" in r:
        print("stability      hottest-25%% sets overlap %.2f (Jaccard) between prompts" % r["hot_set_jaccard_between_prompts"])
    if r.get("prefill_top25_predicts_decode") is not None:
        print("prefill->decode %.0f%% of decode activations hit the prompt's own top-25%% prefill experts"
              % (100 * r["prefill_top25_predicts_decode"]))


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    if a[0] == "capture-mlx":
        return capture_main(a[1:])
    if a[0] == "analyze" and len(a) > 1:
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        fr = tuple(float(x) for x in opt("--cache-frac", "0.125,0.25,0.5").split(","))
        mb = opt("--expert-mb")
        r = analyze(a[1], float(mb) if mb else None, fr)
        print(json.dumps(r, indent=1)) if "--json" in a else show(r)
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
