#!/usr/bin/env python3
"""Quality gate for changes beyond plain settings (references/discovery.md, safety tiers).

  python3 quality.py make-set [--n 60] [--seed 1] > evalset.jsonl
  python3 quality.py run CONFIG.json --set evalset.jsonl --out NAME.quality.jsonl [--max-tokens 512]
  python3 quality.py compare REF.quality.jsonl CAND.quality.jsonl [--noise REF2.quality.jsonl]
                             [--tier 1|2] [--max-drop 0.02] [--ppl-ref X --ppl-cand Y] [--max-ppl-rise 0.01]
                             [--json]

  PY_WITH_MLX quality.py ppl-mlx MODEL --text FILE [--seq-len 512] [--max-chunks 64] [--patch PATCH.py]

make-set  deterministic tasks with checkable answers: arithmetic, multiplication, sorting, word problems,
          word-list reversal, counting, and needle retrieval in a ~1.5K-token document. Add your own items in
          the same JSONL format: {"id", "kind": "number"|"list"|"text", "prompt", "answer"}. Real workload
          prompts with known answers are worth more than these.
run       greedy (temperature 0) answers from a running server (a bench.py config). Start the server yourself:
          bench.py stops the servers it launches at the end of each run. Writes one JSONL row per item.
compare   accuracy, items that flipped right->wrong and wrong->right (with a two-sided sign test), share of
          identical outputs and mean shared-prefix length.
          --noise: a second baseline run. Its agreement with REF is the noise floor: on Metal, greedy outputs
          can differ between runs of the same engine (batching, kernel choice), so "identical" is judged
          against what the baseline does to itself.
ppl-mlx   perplexity of an mlx-lm model on a local text file (offline; no datasets package). Use text like the
          real workload (agent transcripts, code, docs). --patch runs a Python file first, so a monkeypatched
          variant (e.g. a routing change) is measured exactly as served. Prints {"ppl": X, ...}; pass X as
          --ppl-ref / --ppl-cand. For llama.cpp use `llama-perplexity -m MODEL -f FILE` instead.
Verdicts:
  tier 1 (claims the same output: engine or kernel change that should be exact)
          PASS if identical-output share >= the noise floor minus 5 points (no --noise: >= 95%) and no item
          flipped right->wrong beyond the floor's own flips.
  tier 2 (changes the output on purpose: routing, skipping experts, lower precision, ...)
          Needs BOTH parts; otherwise the verdict is INCONCLUSIVE, never PASS:
          - task set: accuracy dropped by at most --max-drop (absolute, default 0.02), right->wrong flips not
            significant (sign test p >= 0.05), and the set can resolve the tolerance: at least 1/--max-drop
            items and a baseline accuracy of at least 50% (a model that fails most items cannot show a drop);
          - perplexity: --ppl-ref and --ppl-cand from the engine's own tool on the same text for both arms
            (llama.cpp `llama-perplexity -f FILE`, mlx-lm `python -m mlx_lm perplexity --model M`), with a
            relative rise of at most --max-ppl-rise (default 0.01 = 1%).
          Real workload prompts with known answers make the best task set; this built-in one is a smoke test.
"""
import json, math, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WORDS = ("apple river stone cloud lamp garden mirror pencil rocket violin tiger ocean candle forest bridge "
         "silver window planet ladder orange").split()
SUFFIX = "\nGive the final answer on the last line, in the form: ANSWER: <answer>"


def make_set(n=60, seed=1):
    import bench
    rng = random.Random(seed)
    kinds = ["add", "mul", "sort", "word", "reverse", "count", "needle"]
    items = []
    for i in range(n):
        k = kinds[i % len(kinds)]
        if k == "add":
            a, b, c = rng.randint(1000, 9999), rng.randint(1000, 9999), rng.randint(100, 999)
            items.append(("number", "What is %d + %d - %d?" % (a, b, c), str(a + b - c)))
        elif k == "mul":
            a, b = rng.randint(12, 99), rng.randint(101, 999)
            items.append(("number", "What is %d * %d?" % (a, b), str(a * b)))
        elif k == "sort":
            xs = rng.sample(range(1, 500), 7)
            items.append(("list", "Sort these numbers in ascending order: %s." % ", ".join(map(str, xs)),
                          ", ".join(map(str, sorted(xs)))))
        elif k == "word":
            s, h, extra = rng.randint(40, 90), rng.randint(2, 6), rng.randint(5, 40)
            items.append(("number", "A cyclist rides at %d km/h for %d hours, then another %d km. How many km "
                                    "did the cyclist ride in total?" % (s, h, extra), str(s * h + extra)))
        elif k == "reverse":
            ws = rng.sample(WORDS, 6)
            items.append(("text", "Reverse the order of these words: %s." % " ".join(ws), " ".join(reversed(ws))))
        elif k == "count":
            target = rng.choice(WORDS)
            ws = [rng.choice(WORDS) for _ in range(30)]
            items.append(("number", "How many times does the word '%s' appear in this list? %s"
                          % (target, " ".join(ws)), str(ws.count(target))))
        else:
            doc, codes = bench.document(1500, seed * 1000 + i, needles=1, question="", unique=False)
            items.append(("text", doc + "\n\nWhat is secret code number 1 in the document above?", codes[0]))
    return [{"id": "%s-%03d" % (kinds[i % len(kinds)], i), "kind": k, "prompt": p + SUFFIX, "answer": ans}
            for i, (k, p, ans) in enumerate(items)]


def final_part(text):
    t = text.split("</think>")[-1]
    m = list(re.finditer(r"ANSWER:\s*(.+)", t, re.I))
    return m[-1].group(1).strip() if m else t[-400:]


def grade(item, text):
    ans, part = item["answer"], final_part(text)
    num = lambda s: [x.replace(",", "") for x in re.findall(r"-?\d[\d,]*", s)]
    if item["kind"] == "number":
        n = num(part)
        return bool(n) and n[-1] == ans
    if item["kind"] == "list":
        want = ans.replace(" ", "").split(",")
        n = num(part)
        return n[-len(want):] == want
    norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    return " ".join(norm(ans)) in " ".join(norm(part))


def run(cfg_path, set_path, out_path, max_tokens=512):
    import bench
    cfg = {k: v for k, v in json.load(open(cfg_path)).items() if not k.startswith("_")}
    srv = bench.Server(cfg)
    if not srv.healthy():
        sys.exit("server at %s is not answering; start it first" % srv.base)
    items = [json.loads(l) for l in open(set_path) if l.strip()]
    ok = 0
    with open(out_path, "w") as f:
        for it in items:
            row = {"id": it["id"], "kind": it["kind"]}
            try:
                r = srv.chat(it["prompt"], max_tokens, temperature=0)
                row.update(text=r["text"], completion_tokens=r["completion_tokens"], ok=grade(it, r["text"]))
            except Exception as e:
                row.update(text="", ok=False, error=str(e)[:300])
            ok += row["ok"]
            f.write(json.dumps(row) + "\n")
            f.flush()
    print("%s: %d/%d correct (%.1f%%) -> %s" % (cfg.get("name", cfg_path), ok, len(items), 100.0 * ok / len(items), out_path))


def ppl_mlx(model_path, text_path, seq_len=512, max_chunks=64, patch=None):
    import runpy
    if patch:
        runpy.run_path(patch, run_name="quality_patch")
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load as mlx_load
    model, tok = mlx_load(model_path)
    ids = tok.encode(open(text_path).read())
    chunks = [ids[i:i + seq_len + 1] for i in range(0, len(ids) - seq_len, seq_len)][:max_chunks]
    if not chunks:
        sys.exit("text too short for one chunk of %d tokens" % seq_len)
    nll, n = 0.0, 0
    for c in chunks:
        x = mx.array([c])
        logits = model(x[:, :-1]).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, x[:, 1:], reduction="sum")
        nll += loss.item(); n += len(c) - 1
    return {"ppl": round(math.exp(nll / n), 4), "tokens": n, "chunks": len(chunks), "seq_len": seq_len,
            "patch": patch, "text": text_path}


def load(p):
    return {r["id"]: r for r in (json.loads(l) for l in open(p) if l.strip())}


def prefix_ratio(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b), 1)


def sign_test(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pair(ref, cand):
    ids = sorted(set(ref) & set(cand))
    rw = sum(1 for i in ids if ref[i]["ok"] and not cand[i]["ok"])
    wr = sum(1 for i in ids if not ref[i]["ok"] and cand[i]["ok"])
    same = sum(1 for i in ids if ref[i]["text"] == cand[i]["text"])
    pre = sum(prefix_ratio(ref[i]["text"], cand[i]["text"]) for i in ids) / max(len(ids), 1)
    return {"items": len(ids), "acc_ref": round(sum(ref[i]["ok"] for i in ids) / len(ids), 4),
            "acc_cand": round(sum(cand[i]["ok"] for i in ids) / len(ids), 4), "right_to_wrong": rw,
            "wrong_to_right": wr, "sign_test_p": round(sign_test(rw, wr), 4),
            "identical_share": round(same / len(ids), 4), "mean_prefix_share": round(pre, 4)}


def compare(ref_p, cand_p, noise_p=None, tier=2, max_drop=0.02, ppl_ref=None, ppl_cand=None, max_ppl_rise=0.01):
    ref, cand = load(ref_p), load(cand_p)
    r = pair(ref, cand)
    r["tier"] = tier
    floor = pair(ref, load(noise_p)) if noise_p else None
    if floor:
        r["noise_floor"] = floor
    r["acc_delta"] = round(r["acc_cand"] - r["acc_ref"], 4)
    reasons = []
    if tier == 1:
        need = floor["identical_share"] - 0.05 if floor else 0.95
        if r["identical_share"] < need:
            reasons.append("identical outputs %.0f%% < %.0f%% (%s)" % (100 * r["identical_share"], 100 * need,
                           "noise floor - 5" if floor else "no --noise run; default 95%"))
        allowed = floor["right_to_wrong"] if floor else 0
        if r["right_to_wrong"] > allowed:
            reasons.append("%d items flipped right->wrong (floor %d)" % (r["right_to_wrong"], allowed))
    unresolved = []
    if tier != 1:
        if -r["acc_delta"] > max_drop:
            reasons.append("accuracy dropped %.1f points > %.1f allowed" % (-100 * r["acc_delta"], 100 * max_drop))
        if r["right_to_wrong"] > r["wrong_to_right"] and r["sign_test_p"] < 0.05:
            reasons.append("right->wrong flips are significant (p=%.3f)" % r["sign_test_p"])
        if 1.0 / r["items"] > max_drop:
            unresolved.append("set too small: one item is %.1f points, coarser than --max-drop %.1f (make-set --n %d)"
                              % (100.0 / r["items"], 100 * max_drop, int(math.ceil(1 / max_drop))))
        if r["acc_ref"] < 0.5:
            unresolved.append("baseline accuracy %.0f%% < 50%%: this set cannot show a drop for this model; use "
                              "prompts it answers well (the real workload)" % (100 * r["acc_ref"]))
        if ppl_ref is not None and ppl_cand is not None:
            rise = ppl_cand / ppl_ref - 1
            r["ppl_ref"], r["ppl_cand"], r["ppl_rise"] = ppl_ref, ppl_cand, round(rise, 4)
            if rise > max_ppl_rise:
                reasons.append("perplexity rose %.2f%% > %.2f%% allowed" % (100 * rise, 100 * max_ppl_rise))
        else:
            unresolved.append("no perplexity comparison (--ppl-ref/--ppl-cand)")
    r["verdict"] = "FAIL" if reasons else ("INCONCLUSIVE" if unresolved else "PASS")
    r["reasons"] = reasons
    if unresolved:
        r["unresolved"] = unresolved
    return r


def main():
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    if a[0] == "make-set":
        for it in make_set(int(opt("--n", 60)), int(opt("--seed", 1))):
            print(json.dumps(it))
    elif a[0] == "run" and len(a) > 1:
        run(a[1], opt("--set") or sys.exit("--set is required"), opt("--out") or sys.exit("--out is required"),
            int(opt("--max-tokens", 512)))
    elif a[0] == "ppl-mlx" and len(a) > 1:
        print(json.dumps(ppl_mlx(a[1], opt("--text") or sys.exit("--text is required"), int(opt("--seq-len", 512)),
                                 int(opt("--max-chunks", 64)), opt("--patch"))))
    elif a[0] == "compare" and len(a) > 2:
        f = lambda k: float(opt(k)) if opt(k) is not None else None
        r = compare(a[1], a[2], opt("--noise"), int(opt("--tier", 2)), float(opt("--max-drop", 0.02)),
                    f("--ppl-ref"), f("--ppl-cand"), float(opt("--max-ppl-rise", 0.01)))
        if "--json" in a:
            print(json.dumps(r, indent=1))
        else:
            for k, v in r.items():
                print("%-18s %s" % (k, v))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
