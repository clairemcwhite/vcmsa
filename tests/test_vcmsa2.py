"""vcmsa2 tests on synthetic embeddings (no language model needed)."""
import numpy as np
import pytest

from vcmsa2.align import (Column, OrderGraph, Params, _heaviest_colinear, _monotone_match, align,
                          merge_adjacent,
                          reciprocal_best_hits, prepare)
from vcmsa2.io import format_fasta, read_alignment_fasta, read_fasta

AAS = "ACDEFGHIKLMNPQRSTVWY"


def synthetic_family(n_seqs=6, n_cols=40, dim=64, noise=0.3, p_delete=0.15, n_insert=3, context=0.3,
                     seed=0):
    """Sequences drawn from a shared set of columns, plus unique inserted residues.

    Each true column has its own random direction; residues are that direction plus noise,
    so the right answer is known. Returns seqs, embeddings and the true column of each
    residue (-1 for insertions).
    """
    rng = np.random.default_rng(seed)
    col_vecs = rng.normal(size=(n_cols, dim))
    seqs, embs, truth = [], [], []
    for _ in range(n_seqs):
        cols = [c for c in range(n_cols) if rng.random() > p_delete]
        for _ in range(n_insert):
            cols.insert(rng.integers(len(cols) + 1), -1)
        own = np.array([(col_vecs[c] if c >= 0 else rng.normal(size=dim)) + noise * rng.normal(size=dim)
                        for c in cols])
        # Like PLM embeddings, each residue also carries some of its neighbours' signal
        ctx = np.zeros_like(own)
        ctx[1:] += own[:-1]
        ctx[:-1] += own[1:]
        vecs = own + context * ctx
        seqs.append("".join(rng.choice(list(AAS), len(cols))))
        embs.append(np.array(vecs, dtype=np.float32))
        truth.append(cols)
    return seqs, embs, truth


def column_pairs(rows, truth):
    """Fraction of truly homologous residue pairs that ended up in the same column."""
    col_of = []
    for row in rows:
        col_of.append([k for k, ch in enumerate(row) if ch != "-"])
    hit = tot = 0
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            pos_b = {c: i for i, c in enumerate(truth[b]) if c >= 0}
            for i, c in enumerate(truth[a]):
                if c >= 0 and c in pos_b:
                    tot += 1
                    hit += col_of[a][i] == col_of[b][pos_b[c]]
    return hit / tot


def test_heaviest_colinear_drops_crossing_pair():
    a = np.array([0, 1, 2, 3])
    b = np.array([0, 3, 2, 3])            # (1,3) crosses (2,2)
    w = np.array([1.0, 0.1, 1.0, 1.0])
    # (3,3) also conflicts with (1,3) on b; best chain is 0,2,3
    assert _heaviest_colinear(a, b, w).tolist() == [True, False, True, True]


def test_monotone_match_respects_order():
    S = np.array([[0.9, -1, -1],
                  [-1, -1, 0.8],
                  [-1, 0.7, -1]])          # row 2 can't match col 1 once row 1 took col 2
    m = _monotone_match(S)
    assert m[0] == 0
    assert (m[1], m[2]) in [(2, -1), (-1, 1)]
    assert m[1] == 2                      # 0.8 > 0.7


def test_order_graph_rejects_cycle():
    pos_of = np.array([0, 1, 0, 1])      # residues 0,1 in seq 0; residues 2,3 in seq 1
    og = OrderGraph(2, pos_of)
    assert og.try_add({0: 0, 1: 3})        # seq0 pos0 with seq1 pos1
    assert not og.try_add({0: 1, 1: 2})    # seq0 pos1 with seq1 pos0: crosses the first
    assert len(og.ordered()) == 1


def test_rbh_identical_sequences():
    rng = np.random.default_rng(1)
    e = rng.normal(size=(20, 16)).astype(np.float32)
    X, off = prepare([e, e.copy()], center=False)
    g1, g2, w = reciprocal_best_hits(X, off)
    assert sorted(zip(g1 - off[0], g2 - off[1])) == [(i, i) for i in range(20)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_align_recovers_synthetic_columns(seed):
    seqs, embs, truth = synthetic_family(seed=seed)
    rows = align(seqs, embs)
    assert len({len(r) for r in rows}) == 1
    assert [r.replace("-", "") for r in rows] == seqs
    assert column_pairs(rows, truth) > 0.95


def test_align_handles_two_and_one_sequences():
    seqs, embs, _ = synthetic_family(n_seqs=2)
    rows = align(seqs, embs, Params())
    assert [r.replace("-", "") for r in rows] == seqs
    assert align(seqs[:1], embs[:1]) == seqs[:1]


def test_fasta_roundtrip(tmp_path):
    p = tmp_path / "a.fa"
    p.write_text(">s1 desc\nACD-EF\n>s2\nAC\nDEF\n")
    assert read_fasta(p) == (["s1", "s2"], ["ACDEF", "ACDEF"])
    q = tmp_path / "b.fa"
    q.write_text(format_fasta(["x", "y"], ["AC-D", "ACED"]))
    assert read_alignment_fasta(q) == (["x", "y"], ["AC-D", "ACED"])


def test_merge_adjacent_never_overlaps():
    # Columns: {0} {1} {0}. Merging the pairs independently would put sequence 0 twice.
    X = np.ones((3, 4), dtype=np.float32) / 2
    order = [Column({0: 0}, X), Column({1: 1}, X), Column({0: 2}, X)]
    merged = merge_adjacent(order, X, threshold=-1.0)
    assert sorted(g for c in merged for g in c.members.values()) == [0, 1, 2]


def test_column_consistency_scores():
    from vcmsa2.consistency import column_consistency

    seqs, embs, truth = synthetic_family(seed=0)
    rows = align(seqs, embs)
    residue, column, count = column_consistency(rows, embs)
    assert residue.shape == (len(rows), len(rows[0])) and column.shape == (len(rows[0]),)
    assert (count == [sum(r[c] != "-" for r in rows) for c in range(len(rows[0]))]).all()
    assert np.isnan(column[count < 2]).all() and not np.isnan(column[count >= 2]).any()
    # Shuffling residues across columns must lower consistency
    rng = np.random.default_rng(0)
    shuffled = [embs[0][rng.permutation(len(embs[0]))]] + list(embs[1:])
    assert np.nanmean(column_consistency(rows, shuffled)[1]) < np.nanmean(column)


def test_column_consistency_rejects_mismatched_embeddings():
    from vcmsa2.consistency import column_consistency

    seqs, embs, _ = synthetic_family(n_seqs=3)
    rows = align(seqs, embs)
    with pytest.raises(ValueError):
        column_consistency(rows, [embs[0][:-1]] + list(embs[1:]))


def test_cli_scores_and_html(tmp_path):
    from vcmsa2.cli import main

    seqs, embs, _ = synthetic_family(n_seqs=4)
    names = [f"s{i}" for i in range(4)]
    fa = tmp_path / "in.fa"
    fa.write_text("".join(f">{n}\n{s}\n" for n, s in zip(names, seqs)))
    npz = tmp_path / "emb.npz"
    np.savez(npz, names=np.array(names), seqs=np.array(seqs), *embs)
    main(["-i", str(fa), "--emb-in", str(npz), "-o", str(tmp_path / "out.fa"),
          "--scores", str(tmp_path / "s.tsv"), "--html", str(tmp_path / "v.html")])
    assert (tmp_path / "s.tsv").read_text().startswith("column\tn_residues")
    assert '"rows"' in (tmp_path / "v.html").read_text()
    # an existing alignment can be re-scored without realigning
    main(["-i", str(tmp_path / "out.fa"), "--aligned", "--emb-in", str(npz), "--scores", str(tmp_path / "s2.tsv")])
    assert (tmp_path / "s2.tsv").read_text() == (tmp_path / "s.tsv").read_text()


@pytest.mark.parametrize("refine", ["full", "free", "none"])
def test_alignment_independent_of_input_order(refine):
    seqs, embs, _ = synthetic_family(n_seqs=8, noise=0.6, seed=3)
    rows = align(seqs, embs, Params(refine=refine))
    perm = np.random.default_rng(1).permutation(len(seqs))
    rows_p = align([seqs[i] for i in perm], [embs[i] for i in perm], Params(refine=refine))
    assert [rows_p[list(perm).index(i)] for i in range(len(seqs))] == rows
