"""How much does the input order of sequences change vcmsa2's alignment?

usage: python benchmarks/order_sensitivity.py EMB_DIR BALIBASE_DIR [--shuffles 3] [--param k=v ...]
For each case, aligns the original order plus N random permutations and reports the SP/TC
range and the fraction of residue pairs whose alignment differs between orders.
"""
import argparse
import glob
import os
import time

import numpy as np
from Bio import AlignIO

from run_bench import load_case
from score import core_mask, residue_columns, score
from vcmsa2.align import Params, align


def aligned_pairs(rows):
    """Set of (seq_a, res_a, seq_b, res_b) pairs placed in the same column."""
    cols = residue_columns(rows)
    by_col = {}
    for s, m in enumerate(cols):
        for r, c in m.items():
            by_col.setdefault(c, []).append((s, r))
    out = set()
    for members in by_col.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                out.add(members[i] + members[j])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("emb_dir")
    ap.add_argument("bb_dir")
    ap.add_argument("--shuffles", type=int, default=3)
    ap.add_argument("--param", nargs="*", default=[])
    ap.add_argument("--cases", nargs="*")
    a = ap.parse_args()
    params = Params()
    for kv in a.param:
        k, v = kv.split("=")
        cur = getattr(params, k)
        setattr(params, k, v == "True" if isinstance(cur, bool) else type(cur)(v))

    stats = []
    for npz in sorted(glob.glob(os.path.join(a.emb_dir, "*.npz"))):
        name = os.path.basename(npz)[:-4]
        if a.cases and name not in a.cases:
            continue
        rv = "RV" + name[3:5]
        ref = AlignIO.read(os.path.join(a.bb_dir, rv, name + ".msf"), "msf")
        rn, rr = [r.id for r in ref], [str(r.seq) for r in ref]
        core = core_mask(os.path.join(a.bb_dir, rv, name + ".xml"), len(rr[0]))
        names, seqs, embs = load_case(npz, list(range(-20, -4)))
        rng = np.random.default_rng(0)
        perms = [np.arange(len(seqs))] + [rng.permutation(len(seqs)) for _ in range(a.shuffles)]
        sps, tcs, pair_sets, dt = [], [], [], 0.0
        for p in perms:
            t = time.time()
            rows_p = align([seqs[i] for i in p], [embs[i] for i in p], params)
            dt += time.time() - t
            rows = [None] * len(seqs)
            for k, i in enumerate(p):
                rows[i] = rows_p[k]
            sp, tc = score(names, rows, rn, rr, core)
            sps.append(sp)
            tcs.append(tc)
            pair_sets.append(aligned_pairs(rows))
        base = pair_sets[0]
        diff = np.mean([len(base ^ s) / max(len(base | s), 1) for s in pair_sets[1:]])
        stats.append((name, sps, tcs, diff))
        print(f"{name}\tSP {min(sps):.3f}-{max(sps):.3f}\tTC {min(tcs):.3f}-{max(tcs):.3f}\t"
              f"pairs differing {diff:.3f}\t{dt / len(perms):.1f}s", flush=True)

    for rv in ("11", "12"):
        sub = [s for s in stats if s[0][3:5] == rv]
        if not sub:
            continue
        print(f"RV{rv} n={len(sub)}  mean SP original {np.mean([s[1][0] for s in sub]):.3f}  "
              f"mean SP over orders {np.mean([np.mean(s[1]) for s in sub]):.3f}  "
              f"mean SP range {np.mean([max(s[1]) - min(s[1]) for s in sub]):.3f}  "
              f"cases with SP range > 0.02: {sum(max(s[1]) - min(s[1]) > 0.02 for s in sub)}  "
              f"mean pairs differing {np.mean([s[3] for s in sub]):.3f}")


if __name__ == "__main__":
    main()
