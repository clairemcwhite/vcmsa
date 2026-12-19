"""BAliBASE-style SP and TC scores restricted to reference core-block columns.

usage: python benchmarks/score.py test.fasta ref.msf [ref.xml]
SP: fraction of residue pairs aligned in reference core columns that are aligned in the test.
TC: fraction of reference core columns reproduced exactly in the test.
"""
import re
import sys

from Bio import AlignIO


def residue_columns(rows):
    """For each row, map residue index -> alignment column."""
    out = []
    for row in rows:
        cols, k = {}, 0
        for c, ch in enumerate(row):
            if ch not in "-.~":
                cols[k] = c
                k += 1
        out.append(cols)
    return out


def core_mask(xml_path, ncols):
    if not xml_path:
        return [True] * ncols
    txt = open(xml_path).read()
    m = re.search(r"<colsco-name>coreblock</colsco-name>.*?<colsco-data>([^<]*)", txt, re.S)
    return [v == "1" for v in m.group(1).split()]


def score(test_names, test_rows, ref_names, ref_rows, core):
    ti = {n: i for i, n in enumerate(test_names)}
    order = [ti[n] for n in ref_names]
    test_rows = [test_rows[i] for i in order]
    ref_map = residue_columns(ref_rows)
    test_map = residue_columns(test_rows)
    ref_inv = [{c: k for k, c in m.items()} for m in ref_map]

    sp_hit = sp_tot = tc_hit = tc_tot = 0
    for col, is_core in enumerate(core):
        if not is_core:
            continue
        members = [(s, ref_inv[s][col]) for s in range(len(ref_rows)) if col in ref_inv[s]]
        if len(members) < 2:
            continue
        tc_tot += 1
        ok_all = True
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                (s1, r1), (s2, r2) = members[a], members[b]
                sp_tot += 1
                if test_map[s1][r1] == test_map[s2][r2]:
                    sp_hit += 1
                else:
                    ok_all = False
        tc_hit += ok_all
    return sp_hit / max(sp_tot, 1), tc_hit / max(tc_tot, 1)


def score_files(test_fasta, ref_msf, ref_xml=None):
    from vcmsa2.io import read_alignment_fasta

    tn, tr = read_alignment_fasta(test_fasta)
    ref = AlignIO.read(ref_msf, "msf")
    rn, rr = [r.id for r in ref], [str(r.seq) for r in ref]
    for n, t, r in zip(rn, [tr[tn.index(n)] for n in rn], rr):
        a, b = t.replace("-", "").replace(".", "").upper(), r.replace("-", "").replace(".", "").upper()
        assert a == b, f"sequence mismatch for {n}"
    return score(tn, tr, rn, rr, core_mask(ref_xml, len(rr[0])))


if __name__ == "__main__":
    sp, tc = score_files(*sys.argv[1:4])
    print(f"SP={sp:.3f}\tTC={tc:.3f}")
