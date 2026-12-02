"""The steps of vcmsa2.align, each against a hand-worked case or a small reference
implementation written here (brute force or plain loops).

These tests name the helper functions of src/vcmsa2/align.py directly, so a rewrite that
fuses, renames or removes one of them has to change the matching test; behaviour through
the public API is in test_vcmsa2_align.py. No test here only records the current output.
"""
import itertools
import statistics

import numpy as np
import pytest
from numpy.testing import assert_allclose

from vcmsa2.align import (Column, OrderGraph, _dedup, _heaviest_colinear, _monotone_match,
                          candidate_columns, complete, diagonal_smooth, merge_adjacent,
                          order_columns, prepare, processing_order, reciprocal_best_hits,
                          to_rows, zscore_rows_cols)

RTOL = 1e-5


# ------------------------------------------------------------------ references

def ref_zscore(S):
    """Mean of row-wise and column-wise z-scores (population standard deviation)."""
    n, m = S.shape
    out = np.zeros((n, m))
    for i in range(n):
        mu, sd = statistics.fmean(S[i]), statistics.pstdev(S[i])
        for j in range(m):
            out[i, j] += (S[i, j] - mu) / sd / 2
    for j in range(m):
        mu, sd = statistics.fmean(S[:, j]), statistics.pstdev(S[:, j])
        for i in range(n):
            out[i, j] += (S[i, j] - mu) / sd / 2
    return out


def ref_smooth(S, k):
    """Mean over the 2k+1 cells on the diagonal through (i, j), cells outside count as 0."""
    n, m = S.shape
    out = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            out[i, j] = sum(S[i + d, j + d] for d in range(-k, k + 1)
                            if 0 <= i + d < n and 0 <= j + d < m) / (2 * k + 1)
    return out


def is_chain(a, b, idx):
    return all(a[x] < a[y] and b[x] < b[y] for x, y in zip(idx, idx[1:]))


def best_chain_weight(a, b, w):
    """Max total weight of a non-empty set of pairs strictly increasing in a and b."""
    best = -np.inf
    for k in range(1, len(a) + 1):
        for idx in itertools.combinations(range(len(a)), k):
            if is_chain(a, b, idx):
                best = max(best, sum(w[list(idx)]))
    return best


def best_monotone_score(S):
    """Max total of S over matchings row -> column (or none) strictly increasing, positive cells only."""
    n, m = S.shape
    best = 0.0
    for choice in itertools.product(range(-1, m), repeat=n):
        used = [(i, j) for i, j in enumerate(choice) if j >= 0]
        if any(S[i, j] <= 0 for i, j in used):
            continue
        if any(j1 >= j2 for (_, j1), (_, j2) in zip(used, used[1:])):
            continue
        best = max(best, sum(S[i, j] for i, j in used))
    return best


def orderable(cols, pos_of):
    """True if the columns ({seq: global residue}) can be put in one order that keeps every
    sequence's residues in order (Kahn's algorithm on the implied precedence graph)."""
    n = len(cols)
    succ = [set() for _ in range(n)]
    by_seq = {}
    for k, c in enumerate(cols):
        for s, g in c.items():
            by_seq.setdefault(s, []).append((pos_of[g], k))
    for lst in by_seq.values():
        lst.sort()
        for (p1, a), (p2, b) in zip(lst, lst[1:]):
            if p1 == p2:
                return False
            succ[a].add(b)
    indeg = [0] * n
    for a in range(n):
        for b in succ[a]:
            indeg[b] += 1
    ready = [k for k in range(n) if indeg[k] == 0]
    seen = 0
    while ready:
        u = ready.pop()
        seen += 1
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    return seen == n


def assert_in_order(ordered, pos_of):
    """Each sequence's residues appear in strictly increasing position along `ordered`."""
    last = {}
    for c in ordered:
        for s, g in c.items():
            assert pos_of[g] > last.get(s, -1)
            last[s] = pos_of[g]


# ------------------------------------------------------------------ 1. prepare

def test_prepare_without_centring_normalises_rows():
    X, off = prepare([np.array([[3.0, 4.0]]), np.array([[0.0, 2.0], [5.0, 0.0]])], center=False)
    assert X.dtype == np.float32
    assert off.tolist() == [0, 1, 3]
    assert_allclose(X, [[0.6, 0.8], [0, 1], [1, 0]], rtol=RTOL, atol=1e-7)


def test_prepare_centres_over_all_residues_of_all_sequences():
    X, off = prepare([np.array([[1.0, 1.0]]), np.array([[3.0, 1.0], [2.0, 4.0]])], center=True)
    # mean (2, 2): centred rows (-1,-1), (1,-1), (0,2)
    s = 1 / np.sqrt(2)
    assert_allclose(X, [[-s, -s], [s, -s], [0, 1]], rtol=RTOL, atol=1e-7)
    assert off.tolist() == [0, 1, 3]


def test_prepare_does_not_modify_inputs():
    e = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    prepare([e], center=True)
    assert e.tolist() == [[1.0, 2.0], [3.0, 4.0]]


# ------------------------------------------------------------------ 2. similarity transforms

def test_diagonal_smooth_k0_is_identity():
    S = np.arange(6.0).reshape(2, 3)
    assert_allclose(diagonal_smooth(S, 0), S)


def test_diagonal_smooth_hand_worked():
    S = np.array([[1.0, 2.0], [3.0, 4.0]])
    # (0,0): (0 + 1 + 4)/3, (0,1): (0 + 2 + 0)/3, (1,0): (0 + 3 + 0)/3, (1,1): (1 + 4 + 0)/3
    assert_allclose(diagonal_smooth(S, 1), np.array([[5, 2], [3, 5]]) / 3)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_diagonal_smooth_matches_reference(k):
    S = np.random.default_rng(k).normal(size=(5, 7)).astype(np.float32)
    assert_allclose(diagonal_smooth(S, k), ref_smooth(S.astype(np.float64), k), rtol=RTOL, atol=1e-6)


def test_zscore_rows_cols_matches_reference():
    S = np.random.default_rng(0).normal(size=(6, 4))
    assert_allclose(zscore_rows_cols(S), ref_zscore(S), rtol=1e-6, atol=1e-6)


def test_zscore_rows_cols_hand_worked():
    S = np.array([[0.0, 2.0], [2.0, 4.0]])
    # rows: [-1, 1] and [-1, 1]; columns: [-1, -1] and [1, 1]
    assert_allclose(zscore_rows_cols(S), [[-1, 0], [0, 1]], atol=1e-6)


# ------------------------------------------------------------------ 2. anchors

@pytest.mark.parametrize("seed", range(6))
def test_heaviest_colinear_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 7
    a = np.sort(rng.integers(0, 6, n)).astype(np.int64)
    b = rng.integers(0, 6, n).astype(np.int64)
    w = rng.uniform(-0.2, 1.0, n)
    keep = _heaviest_colinear(a, b, w)
    idx = np.flatnonzero(keep).tolist()
    assert idx and is_chain(a, b, idx)
    assert w[keep].sum() == pytest.approx(best_chain_weight(a, b, w))


def test_heaviest_colinear_prefers_two_light_pairs_over_one_heavy_crossing_pair():
    a = np.array([0, 1, 2], dtype=np.int64)
    b = np.array([2, 0, 1], dtype=np.int64)          # (0,2) crosses both others
    assert _heaviest_colinear(a, b, np.array([1.5, 1.0, 1.0])).tolist() == [False, True, True]
    assert _heaviest_colinear(a, b, np.array([2.5, 1.0, 1.0])).tolist() == [True, False, False]


def test_heaviest_colinear_empty():
    e = np.zeros(0, dtype=np.int64)
    assert len(_heaviest_colinear(e, e, np.zeros(0))) == 0


def ref_rbh(X, off, zscore, smooth):
    """Reciprocal best hits by definition (no co-linearity filter), as a set of (g1, g2, w)."""
    out = set()
    n = len(off) - 1
    for i in range(n):
        for j in range(i + 1, n):
            S = X[off[i]:off[i + 1]].astype(np.float64) @ X[off[j]:off[j + 1]].astype(np.float64).T
            T = ref_zscore(S) if zscore else S
            T = ref_smooth(T, smooth) if smooth else T
            for r in range(T.shape[0]):
                c = int(np.argmax(T[r]))
                if int(np.argmax(T[:, c])) == r:
                    out.add((r + off[i], c + off[j], S[r, c]))
    return out


def random_set(seed, lens=(6, 8, 7), dim=5):
    rng = np.random.default_rng(seed)
    return prepare([rng.normal(size=(n, dim)).astype(np.float32) for n in lens], center=True)


@pytest.mark.parametrize("zscore", [False, True])
@pytest.mark.parametrize("smooth", [0, 1])
def test_reciprocal_best_hits_match_definition(zscore, smooth):
    X, off = random_set(seed=11 + smooth)
    g1, g2, w = reciprocal_best_hits(X, off, colinear=False, smooth=smooth, zscore=zscore)
    got = sorted(zip(g1.tolist(), g2.tolist()))
    want = ref_rbh(X, off, zscore, smooth)
    assert got == sorted((a, b) for a, b, _ in want)
    weights = {(a, b): v for a, b, v in want}
    assert_allclose(w, [weights[k] for k in zip(g1.tolist(), g2.tolist())], rtol=RTOL, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reciprocal_best_hits_colinear_keeps_heaviest_chain_per_pair(seed):
    X, off = random_set(seed=seed)
    allg1, allg2, allw = reciprocal_best_hits(X, off, colinear=False)
    g1, g2, w = reciprocal_best_hits(X, off, colinear=True)
    seq_of = np.repeat(np.arange(len(off) - 1), np.diff(off))
    full = {(a, b): v for a, b, v in zip(allg1.tolist(), allg2.tolist(), allw.tolist())}
    kept = list(zip(g1.tolist(), g2.tolist()))
    assert set(kept) <= set(full)
    for i, j in itertools.combinations(range(len(off) - 1), 2):
        pairs = [(a, b) for a, b in full if seq_of[a] == i and seq_of[b] == j]
        mine = sorted((a, b) for a, b in kept if seq_of[a] == i and seq_of[b] == j)
        if not pairs:
            assert not mine
            continue
        pairs.sort()
        aa = np.array([a for a, _ in pairs]); bb = np.array([b for _, b in pairs])
        ww = np.array([full[p] for p in pairs])
        assert is_chain(np.array([a for a, _ in mine]), np.array([b for _, b in mine]), list(range(len(mine))))
        assert sum(full[p] for p in mine) == pytest.approx(best_chain_weight(aa, bb, ww), rel=1e-6)


def test_reciprocal_best_hits_single_sequence_has_no_edges():
    X, off = random_set(seed=0, lens=(5,))
    g1, g2, w = reciprocal_best_hits(X, off)
    assert len(g1) == len(g2) == len(w) == 0


def test_reciprocal_best_hits_identical_pair_is_the_diagonal():
    e = np.random.default_rng(2).normal(size=(9, 6)).astype(np.float32)
    X, off = prepare([e, e, e], center=True)
    g1, g2, w = reciprocal_best_hits(X, off, zscore=True, smooth=1)
    want = sorted((i + off[a], i + off[b]) for a, b in [(0, 1), (0, 2), (1, 2)] for i in range(9))
    assert sorted(zip(g1.tolist(), g2.tolist())) == want
    assert_allclose(w, 1.0, rtol=1e-5)


# ------------------------------------------------------------------ 3. columns

def edges(*triples):
    g1, g2, w = zip(*triples)
    return np.array(g1), np.array(g2), np.array(w, dtype=float)


SEQ_OF_3x2 = np.array([0, 0, 1, 1, 2, 2])     # residues 0-1 in seq 0, 2-3 in seq 1, 4-5 in seq 2


def test_candidate_columns_one_per_component():
    E = edges((0, 2, 1.0), (2, 4, 1.0), (0, 4, 0.5), (1, 3, 0.25), (3, 5, 0.25))
    cols = sorted(candidate_columns(E, 6, SEQ_OF_3x2, min_size=2), key=lambda c: -c[0])
    assert [c[1] for c in cols] == [{0: 0, 1: 2, 2: 4}, {0: 1, 1: 3, 2: 5}]
    assert [c[0] for c in cols] == pytest.approx([2.5, 0.5])


def test_candidate_columns_drops_small_components():
    E = edges((0, 2, 1.0), (2, 4, 1.0), (1, 3, 1.0))
    cols = candidate_columns(E, 6, SEQ_OF_3x2, min_size=3)
    assert [c[1] for c in cols] == [{0: 0, 1: 2, 2: 4}]
    assert candidate_columns(E, 6, SEQ_OF_3x2, min_size=4) == []


def test_dedup_keeps_the_most_strongly_connected_residue_per_sequence():
    import igraph
    G = igraph.Graph(n=6, edges=[(0, 2), (0, 4), (1, 2)])
    G.es["weight"] = [1.0, 1.0, 0.1]
    # strengths: residue 0 -> 2.0, residue 1 -> 0.1: residue 0 represents sequence 0
    assert sorted(_dedup([0, 1, 2, 4], G, SEQ_OF_3x2)) == [0, 2, 4]


@pytest.mark.parametrize("seed", range(4))
def test_candidate_columns_invariants_with_repeated_sequences(seed):
    """Components holding a sequence twice are split; every column keeps one residue per
    sequence, at least min_size residues, and is scored by its internal edge weight."""
    rng = np.random.default_rng(seed)
    n_seqs, per = 4, 5
    seq_of = np.repeat(np.arange(n_seqs), per)
    triples = set()
    while len(triples) < 30:
        a, b = rng.integers(0, n_seqs * per, 2)
        if seq_of[a] != seq_of[b]:
            triples.add((int(min(a, b)), int(max(a, b))))
    triples = sorted(triples)
    w = rng.uniform(0.1, 1.0, len(triples))
    weight = {t: x for t, x in zip(triples, w)}
    E = (np.array([t[0] for t in triples]), np.array([t[1] for t in triples]), w)
    cols = candidate_columns(E, n_seqs * per, seq_of, min_size=2)
    used = set()
    for score, members in cols:
        nodes = sorted(members.values())
        assert len(nodes) >= 2
        assert all(seq_of[g] == s for s, g in members.items())
        assert not used & set(nodes)
        used |= set(nodes)
        internal = sum(weight.get((a, b), 0.0) for a, b in itertools.combinations(nodes, 2))
        assert score == pytest.approx(internal)


# ------------------------------------------------------------------ 4. ordering

POS_2x2 = np.array([0, 1, 0, 1])          # residues 0,1 in seq 0 and 2,3 in seq 1


def test_order_columns_keeps_the_stronger_of_two_crossing_columns():
    a, b = {0: 0, 1: 3}, {0: 1, 1: 2}       # cross each other
    for cands in ([(1.0, a), (2.0, b)], [(2.0, b), (1.0, a)]):
        assert order_columns(cands, 2, POS_2x2) == [b]
    assert order_columns([(3.0, a), (2.0, b)], 2, POS_2x2) == [a]


def test_order_columns_orders_by_sequence_position():
    pos_of = np.array([0, 1, 2, 0, 1, 2])
    cols = [(1.0, {0: 2, 1: 5}), (3.0, {0: 0, 1: 3}), (2.0, {0: 1, 1: 4})]
    assert order_columns(cols, 2, pos_of) == [{0: 0, 1: 3}, {0: 1, 1: 4}, {0: 2, 1: 5}]


def test_order_graph_rejects_a_cycle_through_a_third_sequence():
    # seqs 0,1,2 with 2 residues each; globals 0-1, 2-3, 4-5
    pos_of = np.array([0, 1, 0, 1, 0, 1])
    og = OrderGraph(3, pos_of)
    assert og.try_add({0: 0, 1: 3})        # A: s0 pos0, s1 pos1
    assert og.try_add({1: 2, 2: 5})        # B: s1 pos0, s2 pos1  -> B before A
    # C: s0 pos1 (after A), s2 pos0 (before B): C after A, before B, B before A -> cycle
    assert not og.try_add({0: 1, 2: 4})
    assert og.ordered() == [{1: 2, 2: 5}, {0: 0, 1: 3}]


@pytest.mark.parametrize("seed", range(5))
def test_order_columns_matches_greedy_reference(seed):
    """The strongest-first greedy: each candidate is accepted iff it is orderable together
    with the candidates accepted before it, and the result is in a valid order."""
    rng = np.random.default_rng(seed)
    n_seqs, length = 4, 6
    pos_of = np.tile(np.arange(length), n_seqs)
    free = [list(range(s * length, (s + 1) * length)) for s in range(n_seqs)]
    cands = []
    for _ in range(9):
        seqs = rng.choice(n_seqs, size=int(rng.integers(2, n_seqs + 1)), replace=False)
        members = {}
        for s in seqs:
            if free[s]:
                members[int(s)] = free[s].pop(int(rng.integers(len(free[s]))))
        if len(members) >= 2:
            cands.append((float(rng.uniform()), members))
    accepted = []
    for _, m in sorted(cands, key=lambda c: -c[0]):
        if orderable(accepted + [m], pos_of):
            accepted.append(m)
    got = order_columns(cands, n_seqs, pos_of)
    assert sorted(map(sorted, (c.items() for c in got))) == sorted(map(sorted, (c.items() for c in accepted)))
    assert_in_order(got, pos_of)


# ------------------------------------------------------------------ Column

def test_column_sum_add_remove_centroid():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    c = Column({0: 0}, X)
    assert_allclose(c.vsum, [1, 0])
    c.add(1, 1, X)
    assert c.members == {0: 0, 1: 1}
    assert_allclose(c.vsum, [1, 1])
    assert_allclose(c.centroid(), [1 / np.sqrt(2)] * 2, rtol=RTOL)
    c.remove(0, X)
    assert c.members == {1: 1}
    assert_allclose(c.vsum, [0, 1])


def test_column_does_not_alias_the_embedding_matrix():
    X = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    c = Column({0: 0}, X)
    c.add(1, 1, X)
    assert X.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_column_centroid_of_zero_sum_is_finite():
    X = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    assert np.isfinite(Column({0: 0, 1: 1}, X).centroid()).all()


# ------------------------------------------------------------------ 5. completion

def _three_seq_setup(s0_first=(1.0, 0.0, 0.0)):
    u, v, w = np.eye(3)
    X = np.array([s0_first, v, u, v, w, w, u, v], dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    offsets = np.array([0, 2, 6, 8])                # lengths 2, 4, 2
    order = [Column({0: 0, 1: 2, 2: 6}, X), Column({0: 1, 1: 3, 2: 7}, X)]
    return order, offsets, X


def test_processing_order_by_anchored_fraction_then_sequence():
    order, offsets, X = _three_seq_setup()
    # fractions 1, 0.5, 1 and equal fit: ties broken by the sequence string
    assert processing_order(order, offsets, X, ["CC", "AAAA", "BB"]) == [2, 0, 1]
    assert processing_order(order, offsets, X, ["AA", "AAAA", "BB"]) == [0, 2, 1]


def test_processing_order_by_fit_before_sequence():
    order, offsets, X = _three_seq_setup(s0_first=(0.8, 0.6, 0.0))
    # sequence 0 fits its columns worse than sequence 2 does, so comes after it
    assert processing_order(order, offsets, X, ["AA", "AAAA", "BB"]) == [2, 0, 1]


def _two_identical(n_anchor):
    u, v, w = np.eye(3, dtype=np.float32)
    X = np.array([u, v, w, u, v, w])
    offsets = np.array([0, 3, 6])
    order = [Column({0: 0, 1: 3}, X)] if n_anchor else []
    return order, offsets, X


@pytest.mark.parametrize("refine", ["full", "free", "none"])
@pytest.mark.parametrize("n_anchor", [0, 1])
def test_complete_places_unanchored_residues(refine, n_anchor):
    order, offsets, X = _two_identical(n_anchor)
    out = complete(order, offsets, X, 0.0, ["ACD", "ACD"], rounds=2, refine=refine)
    assert [c.members for c in out] == [{0: 0, 1: 3}, {0: 1, 1: 4}, {0: 2, 1: 5}]


def test_complete_unmatched_residue_gets_its_own_column():
    u, v, w, x = np.eye(4, dtype=np.float32)
    X = np.array([u, v, w, u, x, w])                # middle residues unrelated
    offsets = np.array([0, 3, 6])
    order = [Column({0: 0, 1: 3}, X), Column({0: 2, 1: 5}, X)]
    out = complete(order, offsets, X, 0.5, ["ACD", "AXD"], refine="none")
    members = [c.members for c in out]
    assert members[0] == {0: 0, 1: 3} and members[-1] == {0: 2, 1: 5}
    assert sorted(map(sorted, (m.items() for m in members[1:3]))) == [[(0, 1)], [(1, 4)]]


@pytest.mark.parametrize("refine", ["full", "free", "none"])
def test_complete_places_every_residue_once_in_order(refine):
    rng = np.random.default_rng(7)
    embs = [rng.normal(size=(n, 6)).astype(np.float32) for n in (5, 7, 6)]
    X, offsets = prepare(embs)
    seq_of = np.repeat(np.arange(3), np.diff(offsets))
    pos_of = np.arange(len(X)) - offsets[seq_of]
    order = [Column({0: 1, 1: 7, 2: 13}, X)]
    out = complete(order, offsets, X, 0.0, ["AAAAA", "CCCCCCC", "DDDDDD"], rounds=2, refine=refine)
    placed = sorted(g for c in out for g in c.members.values())
    assert placed == list(range(len(X)))
    assert all(c.members for c in out)
    assert_in_order([c.members for c in out], pos_of)


def test_complete_refine_full_can_move_an_anchor():
    """A wrongly anchored residue is moved by 'full' refinement (anchors are re-placed),
    but kept by 'free' (anchors are fixed). Worked by hand: seq 1's residue 1 (vector v)
    is anchored with seq 0's u; with it removed, monotone matching puts it with v."""
    u, v = np.eye(2, dtype=np.float32)
    def setup():
        X = np.array([u, v, u, v])
        return [Column({0: 0, 1: 3}, X)], np.array([0, 2, 4]), X
    order, offsets, X = setup()
    out = complete(order, offsets, X, 0.0, ["AC", "AC"], rounds=2, refine="full")
    assert [c.members for c in out] == [{0: 0, 1: 2}, {0: 1, 1: 3}]
    order, offsets, X = setup()
    out = complete(order, offsets, X, 0.0, ["AC", "AC"], rounds=2, refine="free")
    assert {0: 0, 1: 3} in [c.members for c in out]


# ------------------------------------------------------------------ 6. merging and rows

def test_merge_adjacent_merges_similar_disjoint_neighbours():
    X = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    order = [Column({0: 0}, X), Column({1: 1}, X), Column({2: 2}, X)]
    merged = merge_adjacent(order, X, threshold=0.2)
    assert [c.members for c in merged] == [{0: 0, 1: 1, 2: 2}]


def test_merge_adjacent_respects_threshold():
    X = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)   # cosine 0
    assert len(merge_adjacent([Column({0: 0}, X), Column({1: 1}, X)], X, threshold=0.2)) == 2
    assert len(merge_adjacent([Column({0: 0}, X), Column({1: 1}, X)], X, threshold=-0.5)) == 1


def test_merge_adjacent_never_merges_columns_sharing_a_sequence():
    X = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    merged = merge_adjacent([Column({0: 0}, X), Column({0: 1}, X)], X, threshold=-1.0)
    assert [c.members for c in merged] == [{0: 0}, {0: 1}]


def test_merge_adjacent_merges_only_pairs_above_threshold_after_a_merge():
    # columns a, b, c with cos(a, b) = 0.8 and cos(b, c) = 1: at threshold 0.9 only b and c
    # merge, and the merged column (centroid (0, 1)) is still 0.8 from a, so a stays apart.
    X = np.array([[0.6, 0.8], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    merged = merge_adjacent([Column({0: 0}, X), Column({1: 1}, X), Column({2: 2}, X)], X, threshold=0.9)
    assert [c.members for c in merged] == [{0: 0}, {1: 1, 2: 2}]


def test_to_rows_hand_worked():
    X = np.zeros((3, 2), dtype=np.float32)
    order = [Column({0: 0, 1: 2}, X), Column({0: 1}, X)]
    assert to_rows(order, ["AB", "C"], np.array([0, 2, 3])) == ["AB", "C-"]
    assert to_rows([Column({1: 2}, X), Column({0: 0}, X), Column({0: 1}, X)],
                   ["AB", "C"], np.array([0, 2, 3])) == ["-AB", "C--"]
