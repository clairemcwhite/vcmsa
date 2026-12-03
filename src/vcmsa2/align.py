"""vcMSA2 core: align sequences from per-residue embeddings.

Pipeline
  1. normalise:  centre features over all residues in the set, L2-normalise each residue.
  2. anchors:    reciprocal best hits (RBH) between every sequence pair, filtered to the
                 heaviest co-linear (non-crossing) chain per pair.
  3. columns:    the RBH graph is split into candidate columns (connected components, split
                 by community detection when a sequence appears twice).
  4. ordering:   columns are accepted greedily, strongest first, if they keep the set of
                 columns orderable (i.e. the column graph stays acyclic).
  5. completion: every unplaced run of residues is placed between its flanking columns by
                 DP against column centroids; residues without a good match become new
                 columns, which later sequences can align to.
  6. merging:    adjacent columns with disjoint sequences and similar centroids are merged.
"""
from __future__ import annotations

import bisect
import itertools
import logging
from dataclasses import dataclass
from typing import Sequence

import igraph
import numba
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Params:
    center: bool = True             # subtract the per-feature mean over all residues
    min_anchor_frac: float = 0.5    # anchor columns must contain > this fraction of sequences
    match_threshold: float = 0.0    # min cosine(residue, column centroid) to join a column
    merge_threshold: float = 0.2    # min cosine between centroids to merge adjacent columns
    refine_rounds: int = 2
    refine: str = "full"            # leave-one-out refinement: "full", "free" or "none"
    smooth: int = 0                 # diagonal smoothing half-width for picking best hits
    zscore: bool = True             # z-score pairwise similarities before picking best hits


class Column:
    __slots__ = ("members", "vsum")

    def __init__(self, members: dict[int, int], X: np.ndarray):
        self.members = members                              # seq index -> global residue index
        self.vsum = X[list(members.values())].sum(0)

    def add(self, s: int, g: int, X: np.ndarray):
        self.members[s] = g
        self.vsum += X[g]

    def remove(self, s: int, X: np.ndarray):
        self.vsum -= X[self.members.pop(s)]

    def centroid(self) -> np.ndarray:
        return self.vsum / (np.linalg.norm(self.vsum) + 1e-9)

    def member_cos(self, X: np.ndarray) -> list[float]:
        """Cosine of each member residue (in `members` order) with the centroid."""
        cen = self.centroid()
        return [float(X[g] @ cen) for g in self.members.values()]

    def cos(self, other: "Column") -> float:
        return float(self.centroid() @ other.centroid())


# Largest residue-by-residue similarity matrix kept for the completion steps (bytes).
GRAM_MAX_BYTES = 1 << 30


class Gram:
    """Cosine similarities between all residues, kept from the anchor step.

    G[a, b] = X[a] . X[b] for residues of different sequences and on the diagonal;
    entries between two residues of the same sequence are not computed (zero) and never
    read: a column holds at most one residue per sequence, and a residue is only scored
    against columns its own sequence is not in.
    """
    __slots__ = ("G",)

    def __init__(self, n_res: int):
        self.G = np.zeros((n_res, n_res), dtype=np.float32)

    @staticmethod
    def fits(n_res: int) -> bool:
        return n_res * n_res * 4 <= GRAM_MAX_BYTES

    def scores(self, cols: list["GramColumn"], rows: slice) -> np.ndarray:
        """Cosine of each residue in `rows` with each column's centroid, (len(rows), len(cols))."""
        sizes = np.fromiter((len(c.members) for c in cols), dtype=np.intp, count=len(cols))
        idx = np.fromiter(itertools.chain.from_iterable(c.members.values() for c in cols),
                          dtype=np.intp, count=int(sizes.sum()))
        starts = np.zeros(len(cols), dtype=np.intp)
        np.cumsum(sizes[:-1], out=starts[1:])
        sums = np.add.reduceat(self.G[rows][:, idx], starts, axis=1, dtype=np.float64)
        return sums / np.fromiter((c.norm() for c in cols), dtype=np.float64, count=len(cols))


class GramColumn:
    """A column whose residue-vector sum is represented by its members and the Gram matrix.

    sq = |sum of member vectors|^2 = sum of G over member pairs, updated on add/remove.
    """
    __slots__ = ("members", "sq", "gram")

    def __init__(self, members: dict[int, int], gram: Gram):
        self.members = members
        self.gram = gram
        idx = self._idx()
        self.sq = float(gram.G[np.ix_(idx, idx)].sum(dtype=np.float64))

    def _idx(self) -> np.ndarray:
        return np.fromiter(self.members.values(), dtype=np.intp, count=len(self.members))

    def _dot(self, g: int) -> float:
        """X[g] . (sum of member vectors)."""
        return float(self.gram.G[g, self._idx()].sum(dtype=np.float64))

    def add(self, s: int, g: int, X=None):
        self.sq += 2 * self._dot(g) + float(self.gram.G[g, g])
        self.members[s] = g

    def remove(self, s: int, X=None):
        g = self.members.pop(s)
        self.sq -= 2 * self._dot(g) + float(self.gram.G[g, g])

    def norm(self) -> float:
        return float(np.sqrt(max(self.sq, 0.0))) + 1e-9

    def member_cos(self, X=None) -> list[float]:
        idx = self._idx()
        sums = self.gram.G[np.ix_(idx, idx)].sum(1, dtype=np.float64)
        return (sums / self.norm()).tolist()

    def cos(self, other: "GramColumn") -> float:
        dot = self.gram.G[np.ix_(self._idx(), other._idx())].sum(dtype=np.float64)
        return float(dot / (self.norm() * other.norm()))


def _new_column(members: dict[int, int], X) -> "Column | GramColumn":
    return GramColumn(members, X) if isinstance(X, Gram) else Column(members, X)


# ---------------------------------------------------------------- 1. normalise

def prepare(embs: Sequence[np.ndarray], center: bool = True):
    X = np.concatenate(embs).astype(np.float32)
    if center:
        X -= X.mean(0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    lens = np.array([len(e) for e in embs])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    return X, offsets


# ---------------------------------------------------------------- 2. anchors

@numba.njit(cache=True)
def _heaviest_colinear(a, b, w):
    """Max-weight chain of pairs strictly increasing in both a and b (a is sorted ascending)."""
    n = len(a)
    best = np.zeros(n)
    prev = -np.ones(n, dtype=np.int64)
    for i in range(n):
        best[i] = w[i]
        for j in range(i):
            if a[j] < a[i] and b[j] < b[i] and best[j] + w[i] > best[i]:
                best[i] = best[j] + w[i]
                prev[i] = j
    keep = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return keep
    i = np.argmax(best)
    while i >= 0:
        keep[i] = True
        i = prev[i]
    return keep


def diagonal_smooth(S: np.ndarray, k: int) -> np.ndarray:
    """Average each cell with its +-k neighbours along the diagonal (zero padded)."""
    if k <= 0:
        return S
    n, m = S.shape
    P = np.zeros((n + 2 * k, m + 2 * k), dtype=S.dtype)
    P[k:k + n, k:k + m] = S
    out = np.zeros_like(S)
    for d in range(-k, k + 1):
        out += P[k + d:k + d + n, k + d:k + d + m]
    return out / (2 * k + 1)


def zscore_rows_cols(S: np.ndarray) -> np.ndarray:
    """Average of row- and column-wise z-scores (signal enhancement as in EBA).

    Each axis's deviation from its mean is computed once and reused for the standard
    deviation, in the same operations and order as numpy's own std (sum / n, subtract,
    square, sum / n, sqrt), so the result is bit-identical to S.std.
    """
    zr = _zscore_axis(S, 1)
    zr += _zscore_axis(S, 0)
    zr /= 2
    return zr


def _zscore_axis(S: np.ndarray, axis: int) -> np.ndarray:
    """(S - mean) / (std + 1e-9) along `axis`, as a new array."""
    d = S - S.mean(axis, keepdims=True)
    var = np.add.reduce(np.square(d), axis=axis, keepdims=True)
    np.true_divide(var, np.intp(S.shape[axis]), out=var, casting="unsafe")
    np.sqrt(var, out=var)
    var += 1e-9
    d /= var
    return d


def reciprocal_best_hits(X: np.ndarray, offsets: np.ndarray, colinear: bool = True,
                         smooth: int = 0, zscore: bool = False, gram: Gram | None = None):
    """Return arrays (g1, g2, weight) of RBH edges between all sequence pairs.

    Best hits are picked on the (optionally z-scored and diagonally smoothed) similarity;
    edge weights are always the raw cosine similarity. If `gram` is given, the pairwise
    similarities are also stored in it (both triangles, plus the diagonal).
    """
    n = len(offsets) - 1
    g1s, g2s, ws = [], [], []
    if gram is not None:
        np.einsum("ij,ij->i", X, X, out=gram.G.reshape(-1)[::len(X) + 1])
    for i in range(n):
        Xi = X[offsets[i]:offsets[i + 1]]
        S_all = Xi @ X[offsets[i + 1]:].T
        if gram is not None:
            gram.G[offsets[i]:offsets[i + 1], offsets[i + 1]:] = S_all
            gram.G[offsets[i + 1]:, offsets[i]:offsets[i + 1]] = S_all.T
        for j in range(i + 1, n):
            S = S_all[:, offsets[j] - offsets[i + 1]:offsets[j + 1] - offsets[i + 1]]
            T = zscore_rows_cols(S) if zscore else S
            T = diagonal_smooth(T, smooth)
            row_best = T.argmax(1)
            col_best = T.argmax(0)
            r = np.flatnonzero(col_best[row_best] == np.arange(len(row_best)))
            c = row_best[r]
            w = S[r, c]
            if colinear and len(r):
                keep = _heaviest_colinear(r, c, w.astype(np.float64))
                r, c, w = r[keep], c[keep], w[keep]
            g1s.append(r + offsets[i])
            g2s.append(c + offsets[j])
            ws.append(w)
    if not g1s:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(g1s), np.concatenate(g2s), np.concatenate(ws)


# ---------------------------------------------------------------- 3. columns

def _dedup(nodes: list[int], G: igraph.Graph, seq_of: np.ndarray) -> list[int]:
    """Keep one residue per sequence: the one most strongly connected to the rest."""
    sub = G.subgraph(nodes)
    strength = sub.strength(weights="weight")
    best: dict[int, tuple[float, int]] = {}
    for v, g in enumerate(nodes):
        s = seq_of[g]
        if s not in best or strength[v] > best[s][0]:
            best[s] = (strength[v], g)
    return [g for _, g in best.values()]


def candidate_columns(edges, n_res: int, seq_of: np.ndarray, min_size: int):
    """Split the RBH graph into columns with at most one residue per sequence.

    Returns a list of (score, {seq: residue}) with score = summed internal edge weight.
    """
    g1, g2, w = edges
    G = igraph.Graph(n=n_res, edges=np.column_stack([g1, g2]).tolist(), directed=False)
    G.es["weight"] = w.tolist()

    def finish(nodes):
        if len(nodes) < min_size:
            return None
        if len(set(seq_of[nodes])) < len(nodes):
            nodes = _dedup(nodes, G, seq_of)
            if len(nodes) < min_size:
                return None
        score = sum(G.subgraph(nodes).es["weight"])
        return score, {int(seq_of[g]): int(g) for g in nodes}

    out = []
    for comp in G.connected_components():
        if len(comp) < min_size:
            continue
        if len(set(seq_of[comp])) == len(comp):
            col = finish(comp)
        else:
            sub = G.subgraph(comp)
            parts = sub.community_walktrap(weights="weight", steps=3).as_clustering()
            for part in parts:
                col = finish([comp[v] for v in part])
                if col:
                    out.append(col)
            continue
        if col:
            out.append(col)
    return out


# ---------------------------------------------------------------- 4. ordering

class OrderGraph:
    """Columns accepted so far; each sequence induces a chain over the columns it is in."""

    def __init__(self, n_seqs: int, pos_of: np.ndarray):
        self.pos_of = pos_of
        self.cols: list[dict[int, int]] = []
        self.chain_pos = [[] for _ in range(n_seqs)]   # sorted residue positions per sequence
        self.chain_col = [[] for _ in range(n_seqs)]   # matching column ids

    def _neighbours(self, members, after: bool, strict: bool = False):
        """Nearest accepted column before/after each member in its sequence's chain.

        strict=True is for members already in the chain (skip the column itself).
        """
        out = set()
        for s, g in members.items():
            chain = self.chain_pos[s]
            if after:
                k = (bisect.bisect_right if strict else bisect.bisect_left)(chain, self.pos_of[g])
                if k < len(chain):
                    out.add(self.chain_col[s][k])
            else:
                k = bisect.bisect_left(chain, self.pos_of[g])
                if k > 0:
                    out.add(self.chain_col[s][k - 1])
        return out

    def _successors(self, cid):
        return self._neighbours(self.cols[cid], after=True, strict=True)

    def try_add(self, members: dict[int, int]) -> bool:
        preds = self._neighbours(members, after=False)
        succs = self._neighbours(members, after=True)
        if preds & succs:
            return False
        # Adding the column creates a cycle iff some predecessor is reachable from a successor
        seen, stack = set(succs), list(succs)
        while stack:
            u = stack.pop()
            for v in self._successors(u):
                if v in preds:
                    return False
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        cid = len(self.cols)
        self.cols.append(members)
        for s, g in members.items():
            k = bisect.bisect_left(self.chain_pos[s], self.pos_of[g])
            self.chain_pos[s].insert(k, self.pos_of[g])
            self.chain_col[s].insert(k, cid)
        return True

    def ordered(self) -> list[dict[int, int]]:
        """Topological order of the accepted columns (Kahn, ties broken by relative position)."""
        import heapq

        n = len(self.cols)
        succ = [set() for _ in range(n)]
        indeg = [0] * n
        for chain in self.chain_col:
            for a, b in zip(chain, chain[1:]):
                if b not in succ[a]:
                    succ[a].add(b)
                    indeg[b] += 1
        rel = [np.mean([bisect.bisect_left(self.chain_pos[s], self.pos_of[g]) / len(self.chain_pos[s])
                        for s, g in c.items()]) for c in self.cols]
        heap = [(rel[i], i) for i in range(n) if indeg[i] == 0]
        heapq.heapify(heap)
        out = []
        while heap:
            _, u = heapq.heappop(heap)
            out.append(self.cols[u])
            for v in succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, (rel[v], v))
        return out


def order_columns(cands, n_seqs: int, pos_of: np.ndarray) -> list[dict[int, int]]:
    og = OrderGraph(n_seqs, pos_of)
    n_rejected = 0
    for _, members in sorted(cands, key=lambda c: -c[0]):
        if not og.try_add(members):
            n_rejected += 1
    log.debug("accepted %d anchor columns, rejected %d", len(og.cols), n_rejected)
    return og.ordered()


# ---------------------------------------------------------------- 5. completion

@numba.njit(cache=True)
def _monotone_match(S):
    """Max-score monotone matching of rows to columns where only positive entries may be used.

    Returns match[i] = column matched to row i, or -1.
    """
    n, m = S.shape
    D = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = D[i - 1, j]
            if D[i, j - 1] > best:
                best = D[i, j - 1]
            if S[i - 1, j - 1] > 0 and D[i - 1, j - 1] + S[i - 1, j - 1] > best:
                best = D[i - 1, j - 1] + S[i - 1, j - 1]
            D[i, j] = best
    match = -np.ones(n, dtype=np.int64)
    i, j = n, m
    while i > 0 and j > 0:
        if S[i - 1, j - 1] > 0 and D[i, j] == D[i - 1, j - 1] + S[i - 1, j - 1]:
            match[i - 1] = j - 1
            i -= 1
            j -= 1
        elif D[i, j] == D[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return match


def _place_runs(order: list[Column], s: int, seq_len: int, offset: int, X, tau: float):
    """Place every unplaced residue of sequence s. Modifies `order` in place.

    X is the residue matrix, or a Gram (then `order` holds GramColumns).
    """
    def column_index():
        """Column index of each placed residue of s."""
        return {c.members[s] - offset: k for k, c in enumerate(order) if s in c.members}

    col_of = column_index()
    pos = 0
    while pos < seq_len:
        if pos in col_of:
            pos += 1
            continue
        start = pos
        while pos < seq_len and pos not in col_of:
            pos += 1
        end = pos                                   # run = residues [start, end)
        left = col_of.get(start - 1, -1)
        right = col_of.get(end, len(order))
        cands = order[left + 1:right]
        run = np.arange(start, end) + offset
        if cands and isinstance(X, Gram):
            match = _monotone_match(X.scores(cands, slice(start + offset, end + offset)) - tau)
        elif cands:
            C = np.stack([c.centroid() for c in cands])
            match = _monotone_match((X[run] @ C.T - tau).astype(np.float64))
        else:
            match = -np.ones(len(run), dtype=np.int64)
        # Rebuild the slice between the flanking columns, inserting new columns for
        # unmatched residues right after the last column used by s.
        new_slice: list[Column] = []
        k = 0
        for r, m in zip(run, match):
            if m >= 0:
                new_slice.extend(cands[k:m + 1])
                cands[m].add(s, int(r), X)
                k = m + 1
            else:
                new_slice.append(_new_column({s: int(r)}, X))
        new_slice.extend(cands[k:])
        order[left + 1:right] = new_slice
        col_of = column_index()


def processing_order(order: list[Column], offsets: np.ndarray, X, seqs: Sequence[str]) -> list[int]:
    """Order in which sequences are placed: best anchored first, independent of input order.

    Key: fraction of the sequence's residues in anchor columns, then how well those residues
    match their anchor centroids, then the sequence itself as a deterministic tie-break.
    """
    n = len(offsets) - 1
    frac, fit = np.zeros(n), np.zeros(n)
    for c in order:
        for s, f in zip(c.members, c.member_cos(X)):
            frac[s] += 1
            fit[s] += f
    fit = fit / np.maximum(frac, 1)
    frac = frac / np.diff(offsets)
    return sorted(range(n), key=lambda s: (-round(frac[s], 6), -round(fit[s], 6), seqs[s]))


def _snapshot(order: list[Column]):
    return [tuple(sorted(c.members.items())) for c in order]



def complete(order: list[Column], offsets: np.ndarray, X, tau: float, seqs: Sequence[str],
             rounds: int = 2, refine: str = "full"):
    """Place all unplaced residues, then refine by leave-one-out re-placement.

    refine: "free" re-places each sequence's non-anchor residues; "full" re-places the whole
    sequence (anchors included) against the other sequences' columns, which can also repair
    wrongly ordered anchors; "none" skips refinement. X is the residue matrix, or a Gram
    (then `order` holds GramColumns).
    """
    seq_order = processing_order(order, offsets, X, seqs)
    anchored = {(s, g) for c in order for s, g in c.members.items()}
    for s in seq_order:
        _place_runs(order, s, offsets[s + 1] - offsets[s], offsets[s], X, tau)

    if refine == "none":
        return order
    for r in range(rounds):
        before = _snapshot(order)
        for s in seq_order:
            for c in order:
                g = c.members.get(s)
                if g is not None and (refine != "free" or (s, g) not in anchored):
                    c.remove(s, X)
            order[:] = [c for c in order if c.members]
            _place_runs(order, s, offsets[s + 1] - offsets[s], offsets[s], X, tau)
        if _snapshot(order) == before:
            log.debug("refinement converged after %d rounds", r + 1)
            break
    return order


# ---------------------------------------------------------------- 6. merging

def merge_adjacent(order: list[Column], X, threshold: float) -> list[Column]:
    changed = True
    while changed:
        changed = False
        sims = [(order[k].cos(order[k + 1]), k)
                for k in range(len(order) - 1)
                if not (order[k].members.keys() & order[k + 1].members.keys())]
        for sim, k in sorted(sims, reverse=True):
            if sim < threshold:
                break
            a, b = order[k], order[k + 1]
            # a may have absorbed its other neighbour earlier in this pass
            if a is None or b is None or a.members.keys() & b.members.keys():
                continue
            for s, g in b.members.items():
                a.add(s, g, X)
            order[k + 1] = None
            changed = True
        order = [c for c in order if c is not None]
    return order


# ---------------------------------------------------------------- driver

def to_rows(order: list[Column], seqs: Sequence[str], offsets: np.ndarray) -> list[str]:
    rows = [["-"] * len(order) for _ in seqs]
    for k, c in enumerate(order):
        for s, g in c.members.items():
            rows[s][k] = seqs[s][g - offsets[s]]
    return ["".join(r) for r in rows]


def align(seqs: Sequence[str], embs: Sequence[np.ndarray], params: Params | None = None) -> list[str]:
    """Align `seqs` given one (len(seq), dim) embedding array per sequence. Returns gapped rows."""
    p = params or Params()
    n = len(seqs)
    assert n == len(embs) and all(len(s) == len(e) for s, e in zip(seqs, embs))
    if n == 1:
        return [seqs[0]]

    X, offsets = prepare(embs, p.center)
    seq_of = np.repeat(np.arange(n), np.diff(offsets))
    pos_of = np.arange(len(X)) - offsets[seq_of]

    # Keep the pairwise similarities for the completion steps when they fit in memory.
    gram = Gram(len(X)) if Gram.fits(len(X)) else None
    edges = reciprocal_best_hits(X, offsets, smooth=p.smooth, zscore=p.zscore, gram=gram)
    min_size = int(n * p.min_anchor_frac) + 1 if n > 2 else 2
    cands = candidate_columns(edges, len(X), seq_of, min_size)
    anchors = order_columns(cands, n, pos_of)
    log.info("%d anchor columns from %d candidates", len(anchors), len(cands))

    space = X if gram is None else gram
    order = [_new_column(dict(m), space) for m in anchors]
    order = complete(order, offsets, space, p.match_threshold, seqs, p.refine_rounds, p.refine)
    order = merge_adjacent(order, space, p.merge_threshold)
    rows = to_rows(order, seqs, offsets)
    for s, r in enumerate(rows):
        assert r.replace("-", "") == seqs[s]
    return rows
