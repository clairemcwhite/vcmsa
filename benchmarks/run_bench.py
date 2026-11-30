"""Run vcmsa2 on cached benchmark embeddings and score against BAliBASE references.

usage: python benchmarks/run_bench.py EMB_DIR BALIBASE_DIR [--layers -20:-4] [--param k=v ...]
"""
import argparse
import glob
import os
import time

import numpy as np

from vcmsa2.align import Params, align
from vcmsa2.io import format_fasta

from score import core_mask, score
from Bio import AlignIO

HIDDEN = 1152


def parse_layers(spec):
    if ":" in spec:
        a, b = map(int, spec.split(":"))
        return list(range(a, b))
    return [int(x) for x in spec.split(",")]


def load_case(npz_path, layers):
    z = np.load(npz_path)
    seqs = [str(s) for s in z["seqs"]]
    embs = []
    for i, s in enumerate(seqs):
        e = z[f"arr_{i}"].reshape(len(s), -1, HIDDEN)[:, layers, :]
        embs.append(e.reshape(len(s), -1).astype(np.float32))
    return [str(n) for n in z["names"]], seqs, embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("emb_dir")
    ap.add_argument("bb_dir")
    ap.add_argument("--layers", default="-20:-4")
    ap.add_argument("--param", nargs="*", default=[])
    ap.add_argument("--out", help="directory to write alignments")
    ap.add_argument("--cases", nargs="*")
    a = ap.parse_args()

    params = Params()
    for kv in a.param:
        k, v = kv.split("=")
        setattr(params, k, type(getattr(params, k))(v) if not isinstance(getattr(params, k), bool) else v == "True")
    layers = parse_layers(a.layers)

    rows = []
    for npz in sorted(glob.glob(os.path.join(a.emb_dir, "*.npz"))):
        name = os.path.basename(npz)[:-4]
        if a.cases and name not in a.cases:
            continue
        rv = "RV" + name[3:5]
        ref = AlignIO.read(os.path.join(a.bb_dir, rv, name + ".msf"), "msf")
        names, seqs, embs = load_case(npz, layers)
        t = time.time()
        aln = align(seqs, embs, params)
        dt = time.time() - t
        rn, rr = [r.id for r in ref], [str(r.seq) for r in ref]
        sp, tc = score(names, aln, rn, rr, core_mask(os.path.join(a.bb_dir, rv, name + ".xml"), len(rr[0])))
        rows.append((name, sp, tc, dt))
        print(f"{name}\t{sp:.3f}\t{tc:.3f}\t{dt:.1f}s", flush=True)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, name + ".fasta"), "w") as f:
                f.write(format_fasta(names, aln))
    for rv in ("RV11", "RV12"):
        sub = [r for r in rows if r[0].startswith("BBS" + rv[2:])]
        if sub:
            print(f"MEAN {rv}\tn={len(sub)}\tSP={np.mean([r[1] for r in sub]):.3f}\tTC={np.mean([r[2] for r in sub]):.3f}")


if __name__ == "__main__":
    main()
