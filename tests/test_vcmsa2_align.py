"""Behaviour of vcmsa2.align() through its public API, on hand-built embeddings.

No language model is loaded. Expected values come from cases any correct aligner must
agree on (one-hot embeddings where homology is unambiguous) and from invariants that
hold for every input (rows degap to the input, transformations the method is defined
to ignore leave the alignment unchanged). No test here only records the current output.
"""
import numpy as np
import pytest

import vcmsa2
from vcmsa2.align import Params, align

AAS = "ACDEFGHIKLMNPQRSTVWY"
ONE_HOT = np.eye(16, dtype=np.float32)


def onehot(*cols):
    """One embedding row per residue: residue k of the sequence lies on axis cols[k]."""
    return ONE_HOT[list(cols)]


def family(n_seqs=6, n_cols=30, dim=48, noise=0.2, p_delete=0.15, n_insert=2, seed=0):
    """Sequences drawn from shared columns (one random direction each) plus insertions.

    Returns seqs, embeddings and the true column of each residue (-1 for insertions).
    Low noise and no neighbour mixing, so the planted columns are well separated.
    """
    rng = np.random.default_rng(seed)
    col_vecs = rng.normal(size=(n_cols, dim))
    seqs, embs, truth = [], [], []
    for _ in range(n_seqs):
        cols = [c for c in range(n_cols) if rng.random() > p_delete]
        for _ in range(n_insert):
            cols.insert(int(rng.integers(len(cols) + 1)), -1)
        vecs = [(col_vecs[c] if c >= 0 else rng.normal(size=dim)) + noise * rng.normal(size=dim)
                for c in cols]
        seqs.append("".join(rng.choice(list(AAS), len(cols))))
        embs.append(np.array(vecs, dtype=np.float32))
        truth.append(cols)
    return seqs, embs, truth


def columns_of(rows):
    """For each row, the alignment column of each of its residues."""
    return [[k for k, ch in enumerate(r) if ch != "-"] for r in rows]


def recovered_fraction(rows, truth):
    """Fraction of truly homologous residue pairs placed in the same column."""
    cols = columns_of(rows)
    hit = tot = 0
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            pos_b = {c: i for i, c in enumerate(truth[b]) if c >= 0}
            for i, c in enumerate(truth[a]):
                if c >= 0 and c in pos_b:
                    tot += 1
                    hit += cols[a][i] == cols[b][pos_b[c]]
    return hit / tot


def assert_valid_alignment(rows, seqs):
    """Invariants of every multiple alignment of `seqs`."""
    assert len(rows) == len(seqs)
    assert len({len(r) for r in rows}) == 1
    assert [r.replace("-", "") for r in rows] == list(seqs)
    width = len(rows[0])
    assert all(any(r[k] != "-" for r in rows) for k in range(width)), "an all-gap column"


# ------------------------------------------------------------------ hand-forced cases

def test_package_exports_align_and_params():
    assert vcmsa2.align is align and vcmsa2.Params is Params


def test_single_sequence_is_returned_unchanged():
    assert align(["ACDE"], [onehot(0, 1, 2, 3)]) == ["ACDE"]


@pytest.mark.parametrize("center", [True, False])
def test_identical_sequences_have_no_gaps(center):
    rows = align(["ACDE"] * 3, [onehot(0, 1, 2, 3)] * 3, Params(center=center))
    assert rows == ["ACDE"] * 3


def test_deletion_opens_one_gap():
    rows = align(["ACDE", "ACE"], [onehot(0, 1, 2, 3), onehot(0, 1, 3)])
    assert rows == ["ACDE", "AC-E"]


def test_insertion_opens_one_gap():
    rows = align(["ACDE", "ACXDE"], [onehot(0, 1, 2, 3), onehot(0, 1, 9, 2, 3)])
    assert rows == ["AC-DE", "ACXDE"]


def test_terminal_extensions():
    assert align(["ACDE", "ACDEFG"], [onehot(0, 1, 2, 3), onehot(0, 1, 2, 3, 10, 11)]) == \
        ["ACDE--", "ACDEFG"]
    assert align(["ACDE", "MACDE"], [onehot(0, 1, 2, 3), onehot(11, 0, 1, 2, 3)]) == \
        ["-ACDE", "MACDE"]


def test_insertions_with_the_same_embedding_share_a_column():
    rows = align(["ACDE", "ACXDE", "ACYDE"],
                 [onehot(0, 1, 2, 3), onehot(0, 1, 9, 2, 3), onehot(0, 1, 9, 2, 3)])
    assert rows == ["AC-DE", "ACXDE", "ACYDE"]


def test_unrelated_insertions_stay_apart_above_their_similarity():
    """After centring, the two one-hot insertions have cosine ~0.05 (worked by hand):
    with both thresholds at 0.3 they may not join each other. Their order is not fixed."""
    seqs = ["ACDE", "ACXDE", "ACYDE"]
    rows = align(seqs, [onehot(0, 1, 2, 3), onehot(0, 1, 8, 2, 3), onehot(0, 1, 9, 2, 3)],
                 Params(match_threshold=0.3, merge_threshold=0.3))
    assert_valid_alignment(rows, seqs)
    assert len(rows[0]) == 6
    cols = columns_of(rows)
    assert cols[1][2] != cols[2][2]
    # the shared residues A, C, D, E are each in one column
    for k, j in [(0, 0), (1, 1), (2, 3), (3, 4)]:
        assert cols[0][k] == cols[1][j] == cols[2][j]


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("refine", ["full", "free", "none"])
@pytest.mark.parametrize("zscore", [True, False])
def test_three_sequences_with_scattered_deletions(center, refine, zscore):
    rows = align(["ACDEFG", "ACEG", "CDFG"],
                 [onehot(0, 1, 2, 3, 4, 5), onehot(0, 1, 3, 5), onehot(1, 2, 4, 5)],
                 Params(center=center, refine=refine, zscore=zscore))
    assert rows == ["ACDEFG", "AC-E-G", "-CD-FG"]


def test_float64_embeddings_are_accepted():
    rows = align(["ACDE", "ACE"], [onehot(0, 1, 2, 3).astype(np.float64), onehot(0, 1, 3).astype(np.float64)])
    assert rows == ["ACDE", "AC-E"]


def test_identical_random_sequences_align_without_gaps():
    e = np.random.default_rng(5).normal(size=(25, 32)).astype(np.float32)
    seq = "".join(np.random.default_rng(6).choice(list(AAS), 25))
    assert align([seq, seq], [e, e.copy()]) == [seq, seq]


@pytest.mark.parametrize("seqs, lens", [(["AC", "D"], [2, 2]), (["AC", "DE"], [2, 3]), (["AC"], [2, 2])])
def test_mismatched_inputs_are_rejected(seqs, lens):
    embs = [np.ones((n, 4), dtype=np.float32) for n in lens]
    with pytest.raises((AssertionError, ValueError)):
        align(seqs, embs)


# ------------------------------------------------------------------ planted families

@pytest.mark.parametrize("seed", [0, 1])
def test_family_alignment_is_valid_and_recovers_the_planted_columns(seed):
    seqs, embs, truth = family(seed=seed)
    rows = align(seqs, embs)
    assert_valid_alignment(rows, seqs)
    assert recovered_fraction(rows, truth) > 0.95
    # no two residues from different planted columns share a column
    cols = columns_of(rows)
    planted = {}
    for s, (cs, ts) in enumerate(zip(cols, truth)):
        for k, t in zip(cs, ts):
            if t >= 0:
                assert planted.setdefault(k, t) == t


@pytest.mark.parametrize("params", [
    Params(center=False), Params(zscore=False), Params(smooth=1), Params(smooth=2),
    Params(refine="free"), Params(refine="none"), Params(refine_rounds=0), Params(refine_rounds=4),
    Params(min_anchor_frac=0.0), Params(min_anchor_frac=0.9), Params(match_threshold=0.2),
    Params(merge_threshold=0.5), Params(merge_threshold=-1.0),
], ids=repr)
def test_every_option_gives_a_valid_alignment(params):
    seqs, embs, truth = family(seed=2)
    rows = align(seqs, embs, params)
    assert_valid_alignment(rows, seqs)
    assert recovered_fraction(rows, truth) > 0.9


def test_more_sequences_still_valid():
    seqs, embs, truth = family(n_seqs=12, n_cols=20, seed=4)
    rows = align(seqs, embs)
    assert_valid_alignment(rows, seqs)
    assert recovered_fraction(rows, truth) > 0.95


def test_deterministic():
    seqs, embs, _ = family(seed=3, noise=0.5)
    assert align(seqs, embs) == align(seqs, [e.copy() for e in embs])


def test_does_not_modify_its_inputs():
    seqs, embs, _ = family(seed=3)
    copies = [e.copy() for e in embs]
    align(seqs, embs)
    for e, c in zip(embs, copies):
        np.testing.assert_array_equal(e, c)


# Transformations under which cosines after normalisation are unchanged.

def test_invariant_to_orthogonal_rotation():
    seqs, embs, _ = family(seed=1)
    Q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(48, 48)))
    rotated = [(e.astype(np.float64) @ Q).astype(np.float32) for e in embs]
    assert align(seqs, rotated) == align(seqs, embs)


def test_invariant_to_global_scale():
    seqs, embs, _ = family(seed=1)
    assert align(seqs, [e * 7.5 for e in embs]) == align(seqs, embs)


def test_centred_alignment_invariant_to_a_constant_shift():
    seqs, embs, _ = family(seed=1)
    shift = np.random.default_rng(3).normal(size=48).astype(np.float32)
    assert align(seqs, [e + shift for e in embs]) == align(seqs, embs)


def test_uncentred_alignment_invariant_to_per_residue_scale():
    seqs, embs, _ = family(seed=1)
    rng = np.random.default_rng(4)
    scaled = [e * rng.uniform(0.5, 3.0, size=(len(e), 1)).astype(np.float32) for e in embs]
    p = Params(center=False)
    assert align(seqs, scaled, p) == align(seqs, embs, p)


@pytest.mark.parametrize("params", [Params(), Params(zscore=False, smooth=1), Params(refine="free")], ids=repr)
def test_invariant_to_input_order(params):
    seqs, embs, _ = family(n_seqs=7, seed=5, noise=0.4)
    rows = align(seqs, embs, params)
    perm = [3, 0, 6, 2, 5, 1, 4]
    rows_p = align([seqs[i] for i in perm], [embs[i] for i in perm], params)
    assert [rows_p[perm.index(i)] for i in range(len(seqs))] == rows
