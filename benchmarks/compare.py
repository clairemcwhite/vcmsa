"""Score several directories of FASTA alignments against BAliBASE references.

usage: python benchmarks/compare.py BALIBASE_DIR label=dir [label=dir ...]
Only cases present in every directory are scored.
"""
import os
import sys

import numpy as np

from score import score_files


def main():
    bb, runs = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    cases = sorted(set.intersection(*[{f[:-6] for f in os.listdir(d) if f.endswith(".fasta")}
                                      for d in runs.values()]))
    res = {k: {} for k in runs}
    print("case\t" + "\t".join(f"{k}_SP\t{k}_TC" for k in runs))
    for c in cases:
        rv = "RV" + c[3:5]
        row = [c]
        for k, d in runs.items():
            sp, tc = score_files(os.path.join(d, c + ".fasta"), os.path.join(bb, rv, c + ".msf"),
                                 os.path.join(bb, rv, c + ".xml"))
            res[k][c] = (sp, tc)
            row += [f"{sp:.3f}", f"{tc:.3f}"]
        print("\t".join(row))
    for rv in ("11", "12"):
        sub = [c for c in cases if c[3:5] == rv]
        if not sub:
            continue
        print(f"MEAN RV{rv} (n={len(sub)})\t" + "\t".join(
            f"{np.mean([res[k][c][0] for c in sub]):.3f}\t{np.mean([res[k][c][1] for c in sub]):.3f}" for k in runs))


if __name__ == "__main__":
    main()
