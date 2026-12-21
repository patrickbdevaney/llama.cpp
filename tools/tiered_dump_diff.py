#!/usr/bin/env python3
# Compare two LLAMA_TIERED_DUMP files (deepseek41 tiered experts), e.g. SPAN=off vs SPAN=merge.
# Per forward: first layer where the FFN input, routed ids, per-pair expert outputs or the MoE output differ,
# the max abs diff of every layer tensor, and a self-check of each dump: device pool ids vs the CPU slot maps.
import argparse
import struct
import sys
from collections import defaultdict

import numpy as np

SKIP = 1 << 30


def load(path):
    recs = defaultdict(dict)  # fwd -> {(il, pool, name): array}
    with open(path, "rb") as f:
        while True:
            magic = f.read(4)
            if not magic:
                break
            if magic != b"TDR1":
                sys.exit(f"{path}: bad record magic {magic!r}")
            fwd, il, pool, dtype = struct.unpack("<4i", f.read(16))
            ne = struct.unpack("<4q", f.read(32))
            (nl,) = struct.unpack("<i", f.read(4))
            name = f.read(nl).decode()
            n = ne[0] * ne[1] * ne[2] * ne[3]
            a = np.frombuffer(f.read(4 * n), dtype=np.float32 if dtype == 0 else np.int32)
            # ggml ne0 is fastest: numpy shape is reversed
            recs[fwd][(il, pool, name)] = a.reshape(ne[::-1])
    return recs


def layers_of(r):
    return sorted({k[0] for k in r})


def get(r, il, name, pool=-1):
    return r.get((il, pool, name))


def pools_of(r, il):
    out = {}
    for (l, p, n), a in r.items():
        if l == il and n == "pool_meta":
            lo, hi, has_slot, has_in = (int(x) for x in a.reshape(-1))
            out[p] = (lo, hi, has_slot, has_in)
    return dict(sorted(out.items()))


def pair_sum(r, il):
    # sum over pools of the weighted per-pair outputs: [n_tokens, n_used, n_embd]
    s = None
    for (l, p, n), a in r.items():
        if l == il and n == "pool_weighted":
            a = a.reshape(-1, a.shape[-2], a.shape[-1]).astype(np.float64)
            s = a if s is None else s + a
    return s


def self_check(r, il, tag, limit):
    """device pool ids vs what the CPU maps (fetch mode) or lo/hi say they should be"""
    topk = get(r, il, "topk")
    maps = get(r, il, "maps")
    if topk is None:
        return []
    topk = topk.reshape(-1, topk.shape[-1])  # [n_tokens, n_used]
    planes = maps.reshape(4, -1) if maps is not None else None
    errs = []
    n_inmap = 0
    for p, (lo, hi, has_slot, has_in) in pools_of(r, il).items():
        ids = get(r, il, "pool_ids", p)
        if ids is None:
            errs.append(f"{tag} layer {il} pool {p}: no pool_ids")
            continue
        ids = ids.reshape(topk.shape)
        if has_in:
            pin, pslot = (1, 0) if n_inmap == 0 else (3, 2)
            n_inmap += 1
        else:
            pin, pslot = None, 0
        for t in range(topk.shape[0]):
            for u in range(topk.shape[1]):
                e = int(topk[t, u])
                if pin is not None:
                    inp = planes is not None and planes[pin, e] != 0
                else:
                    inp = lo <= e < hi
                if inp:
                    if has_slot:
                        want = int(planes[pslot, e]) if planes is not None else None
                    else:
                        want = e - lo
                    ok = want is None or int(ids[t, u]) == want
                else:
                    ok = int(ids[t, u]) in (0, SKIP)
                    want = "0 or SKIP"
                if not ok and len(errs) < limit:
                    errs.append(f"{tag} layer {il} pool {p} [{lo},{hi}) token {t} pair {u}: expert {e} "
                                f"in_pool {bool(inp)} device id {int(ids[t, u])} expected {want}")
    return errs


def maxabs(a, b):
    if a is None or b is None:
        return None
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", type=float, default=0.0, help="abs diff counted as equal (default exact)")
    ap.add_argument("--all", action="store_true", help="print every layer, not just up to the first difference")
    ap.add_argument("--limit", type=int, default=20, help="max lines per self-check / pair list")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    for fwd in sorted(set(A) | set(B)):
        ra, rb = A.get(fwd, {}), B.get(fwd, {})
        print(f"=== forward {fwd}")
        for tag, r in (("A", ra), ("B", rb)):
            errs = []
            for il in layers_of(r):
                errs += self_check(r, il, tag, args.limit)
            print(f"  self-check {tag}: {'OK' if not errs else str(len(errs)) + ' mismatches'}")
            for e in errs[: args.limit]:
                print("    " + e)
        first = {}
        for il in sorted(set(layers_of(ra)) & set(layers_of(rb))):
            row = {}
            for name in ("ffn_in", "topk", "weights", "pool_sum", "moe_out"):
                row[name] = maxabs(get(ra, il, name), get(rb, il, name))
            row["pairs"] = maxabs(pair_sum(ra, il), pair_sum(rb, il))
            diff = {k: v for k, v in row.items() if v is not None and (isinstance(v, str) or v > args.tol)}
            for k in diff:
                first.setdefault(k, il)
            if args.all or diff:
                cells = " ".join(f"{k}={v if isinstance(v, str) or v is None else f'{v:.4g}'}" for k, v in row.items())
                print(f"  layer {il}: {cells}")
            if diff and "pairs" in diff and not isinstance(diff["pairs"], str) and "topk" not in diff:
                pa, pb = pair_sum(ra, il), pair_sum(rb, il)
                topk = get(ra, il, "topk").reshape(pa.shape[0], pa.shape[1])
                d = np.max(np.abs(pa - pb), axis=-1)
                bad = np.argwhere(d > args.tol)
                pa_pools, pb_pools = pools_of(ra, il), pools_of(rb, il)
                for t, u in bad[: args.limit]:
                    e = int(topk[t, u])

                    def served(r, pools):
                        out = []
                        for p, (lo, hi, _, _) in pools.items():
                            ids = get(r, il, "pool_ids", p)
                            if ids is not None and int(ids.reshape(pa.shape[:2])[t, u]) not in (SKIP,) and lo <= e < hi:
                                out.append(f"p{p}[{lo},{hi})id{int(ids.reshape(pa.shape[:2])[t, u])}")
                        return ",".join(out) or "-"

                    print(f"    token {t} pair {u} expert {e}: |diff| {d[t, u]:.4g}  A {served(ra, pa_pools)}  B {served(rb, pb_pools)}")
            if diff and not args.all:
                break
        print("  first difference: " + (", ".join(f"{k} @ layer {v}" for k, v in sorted(first.items(), key=lambda x: x[1])) or "none"))


if __name__ == "__main__":
    main()
