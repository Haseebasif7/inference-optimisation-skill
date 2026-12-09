#!/usr/bin/env python3
"""Bytes per tensor category of a GGUF file, read from its header only, as input for ceiling.py.

  python3 gguf_sizes.py MODEL.gguf [--json]

Standard library only. Works on a partial download too (the header is at the start of the file), given the
full size with --size BYTES. Tensor sizes come from the gaps between tensor offsets, so every quant type is
handled, including ones newer than this script.

Categories (llama.cpp tensor names):
  input_embedding  token_embd.weight: one row is read per token, so it is NOT counted in per-token bytes
  lm_head          output.weight (if absent the embedding is tied and serves as the LM head)
  routed_experts   blk.N.ffn_{gate,up,down}_exps (read top_k / n_experts per token)
  shared_expert    blk.N.*_shexp
  draft            layers at or past block_count - nextn_predict_layers (MTP / NextN draft block)
  dense            everything else in the blocks: attention / linear attention, router, norms
Looped models (<arch>.loop.start/end/count, e.g. inkling2_loop): blocks in the loop are read once per pass, so
per-token bytes and the dense_gb / experts_gb keys are pass-weighted; weights_gb keeps the real size for the fit check.
--json prints the ceiling.py keys (dense_gb, experts_gb, lm_head_gb, top_k, n_experts, file_gb,
draft_layer_gb) to merge into a model JSON. Check the draft head yourself: a draft block that reuses the LM head
reads it once per draft step (through its draft vocabulary, if the engine prunes it).
"""
import json, os, re, struct, sys

TYPES = {0: (4, "u8", 1), 1: (4, "i8", 1), 2: (4, "u16", 2), 3: (4, "i16", 2), 4: (4, "u32", 4), 5: (4, "i32", 4),
         6: (4, "f32", 4), 7: (4, "bool", 1), 10: (4, "u64", 8), 11: (4, "i64", 8), 12: (4, "f64", 8)}
FMT = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i", "f32": "<f", "bool": "<?",
       "u64": "<Q", "i64": "<q", "f64": "<d"}


def _str(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _val(f, t):
    if t == 8:
        return _str(f)
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et in TYPES and n > 4096:
            f.seek(n * TYPES[et][2], 1)
            return "<array %d>" % n
        return [_val(f, et) for _ in range(n)]
    name, size = TYPES[t][1], TYPES[t][2]
    return struct.unpack(FMT[name], f.read(size))[0]


def read(path, total=None):
    total = total or os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("%s: not a GGUF file" % path)
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        md = {}
        for _ in range(nkv):
            k = _str(f)
            t, = struct.unpack("<I", f.read(4))
            md[k] = _val(f, t)
        tensors = []
        for _ in range(nt):
            name = _str(f)
            nd, = struct.unpack("<I", f.read(4))
            shape = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, shape, ttype, off))
        align = md.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
    tensors.sort(key=lambda t: t[3])
    sizes = {}
    for i, (name, _, _, off) in enumerate(tensors):
        end = tensors[i + 1][3] if i + 1 < len(tensors) else total - data_start
        sizes[name] = end - off
    return md, tensors, sizes, total


def categorize(md, tensors, sizes):
    arch = md.get("general.architecture", "")
    g = lambda k, d=None: md.get("%s.%s" % (arch, k), d)
    nblk, nextn = g("block_count", 0), g("nextn_predict_layers", 0) or 0
    cats = {k: 0 for k in ("input_embedding", "lm_head", "routed_experts", "shared_expert", "dense",
                           "draft", "draft_experts", "other")}
    names = set(sizes)
    lo, hi, cnt = g("loop.start"), g("loop.end"), g("loop.count") or 1
    passes = lambda i: cnt if lo is not None and hi is not None and lo <= i < hi else 1
    read = {k: 0 for k in cats}
    for name, _, _, _ in tensors:
        b = sizes[name]
        m = re.match(r"blk\.(\d+)\.", name)
        before = dict(cats)
        if name == "token_embd.weight":
            cats["input_embedding"] += b
        elif name == "output.weight":
            cats["lm_head"] += b
        elif m and nextn and int(m.group(1)) >= nblk - nextn:
            cats["draft_experts" if "_exps" in name else "draft"] += b
        elif m and "_exps" in name:
            cats["routed_experts"] += b
        elif m and "_shexp" in name:
            cats["shared_expert"] += b
        elif m:
            cats["dense"] += b
        else:
            cats["other"] += b
        for k in cats:
            if cats[k] != before[k]:
                read[k] += (cats[k] - before[k]) * (passes(int(m.group(1))) if m else 1)
    tied = "output.weight" not in names
    loop = (lo, hi, cnt) if lo is not None and hi is not None and cnt > 1 else None
    return arch, g("expert_count", 0) or 0, g("expert_used_count", 0) or 0, nblk, nextn, cats, tied, read, loop


def main(a):
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    total = int(a[a.index("--size") + 1]) if "--size" in a else None
    md, tensors, sizes, total = read(a[0], total)
    arch, nexp, topk, nblk, nextn, c, tied, r, loop = categorize(md, tensors, sizes)
    G = 1e9
    lm = c["input_embedding"] if tied else c["lm_head"]
    per_token = r["dense"] + r["shared_expert"] + lm + (r["routed_experts"] * topk / nexp if nexp else 0)
    draft_step = c["draft"] + (c["draft_experts"] * topk / nexp if nexp else c["draft_experts"])
    out = {"dense_gb": round((r["dense"] + r["shared_expert"] + r["other"]) / G, 3),
           "experts_gb": round(r["routed_experts"] / G, 3), "top_k": topk, "n_experts": nexp,
           "lm_head_gb": round(lm / G, 3), "file_gb": round(total / G, 3)}
    if loop:
        out["weights_gb"] = round((total - c["input_embedding"] * (not tied)) / G, 3)
        out["_loop"] = "blocks %d-%d run %dx per token; dense/experts are pass-weighted" % (loop[0], loop[1] - 1, loop[2])
    if nextn:
        out["draft_layer_gb"] = round(draft_step / G, 3)
    if "--json" in a:
        print(json.dumps(out, indent=1))
        return
    print("%s: arch %s, %d blocks (%d draft), %d experts top-%d, %d tensors, file %.3f GB"
          % (os.path.basename(a[0]), arch, nblk, nextn, nexp, topk, len(tensors), total / G))
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        if v:
            print("  %-16s %8.3f GB" % (k, v / G))
    if loop:
        print("  looped: blocks %d-%d run %dx per token, so per-token reads count them %d times"
              % (loop[0], loop[1] - 1, loop[2], loop[2]))
    if tied:
        print("  (no output.weight: tied embeddings, the embedding table is read as the LM head)")
    print("bytes read per token (no drafting, short context): %.3f GB" % (per_token / G))
    if nextn:
        print("per draft step: draft block %.3f GB + the draft head (LM head or its pruned vocabulary)" % (draft_step / G))
    print("ceiling.py keys:", json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
