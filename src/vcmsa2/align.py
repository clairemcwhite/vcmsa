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
import functools
import itertools
import logging
from dataclasses import dataclass
from typing import Sequence

import igraph
import numba
import numpy as np

log = logging.getLogger(__name__)


# Signed count sketch of embeddings wider than SKETCH_DIM (Params.sketch_dim). By default the
# sketch width k is chosen per call from the residue count n (sketch_width): SKETCH_DIM while
# n <= SKETCH_FULL_RES, then narrower, so that the pairwise similarity work n^2 * k stays near
# SKETCH_DIM * SKETCH_FULL_RES^2, in steps of SKETCH_STEP and never below SKETCH_MIN.
SKETCH_DIM = 1152
SKETCH_MIN = 384
SKETCH_FULL_RES = 2000
SKETCH_STEP = 128
_SKETCH_SEED = 20261202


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
    sketch_dim: int = -1            # embeddings wider than this are count-sketched to it; 0 = exact;
                                    # -1 = chosen from the input size (sketch_width)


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

@numba.njit(cache=True)
def _add_rows(acc, e):
    """acc[j] += e[i, j] for each row i in order: numpy's float32 column sum, row by row."""
    for i in range(e.shape[0]):
        for j in range(e.shape[1]):
            acc[j] += e[i, j]


def sketch_width(sketch_dim: int, n_res: int, width: int) -> int:
    """The sketch width prepare() gets for embeddings of `width` features: `sketch_dim` itself
    when it is 0 or positive.

    For -1 (the default): embeddings no wider than SKETCH_DIM are not sketched, and wider ones
    are sketched to SKETCH_DIM up to SKETCH_FULL_RES residues and beyond that to the largest
    multiple of SKETCH_STEP at most SKETCH_DIM * (SKETCH_FULL_RES / n_res)^2, so the Gram
    product's n_res^2 * k stays near its value at SKETCH_FULL_RES residues, but never below
    SKETCH_MIN. Depends on the residue count only, not on the order of the sequences.
    """
    if sketch_dim >= 0:
        return sketch_dim
    if width <= SKETCH_DIM:
        return 0
    n2 = max(int(n_res), 1) ** 2
    k = SKETCH_DIM * SKETCH_FULL_RES * SKETCH_FULL_RES // n2 // SKETCH_STEP * SKETCH_STEP
    return max(SKETCH_MIN, min(SKETCH_DIM, k))


@functools.lru_cache(maxsize=8)
def _sketch_signs(d: int) -> np.ndarray:
    """Fixed +-1 sign per input feature (PCG64 with a fixed seed: the same on every platform)."""
    rng = np.random.default_rng(_SKETCH_SEED)
    return (1 - 2 * rng.integers(0, 2, size=d)).astype(np.float32)


def _sketch(e: np.ndarray, k: int) -> np.ndarray:
    """Signed count sketch of the columns of e to k: out[:, j] = sum over f = j mod k of sign[f] e[:, f].

    Linear in each row and independent of every other row, so inner products are kept in
    expectation and the result does not depend on the order of residues or sequences. Each
    output element adds its terms in increasing f, in float32.
    """
    e = np.asarray(e)
    n, d = e.shape
    signs = _sketch_signs(d)
    out = np.empty((n, k), dtype=np.float32)
    rows = max(1, (1 << 18) // max(k, 1))       # a block of out and tmp of about 1 MiB each
    tmp = np.empty((min(rows, max(n, 1)), k), dtype=np.float32)
    for a in range(0, n, rows):
        o = out[a:a + rows]
        w = min(k, d)
        o[:, w:] = 0
        np.multiply(e[a:a + rows, :w], signs[:w], out=o[:, :w], casting="unsafe")
        t = tmp[:len(o)]
        for j in range(k, d, k):
            w = min(k, d - j)
            np.multiply(e[a:a + rows, j:j + w], signs[j:j + w], out=t[:, :w], casting="unsafe")
            o[:, :w] += t[:, :w]
    return out


@numba.njit(cache=True)
def _sketch_into(e, signs, out, acc, center):
    """_sketch of float32 e written into out (rows of X), one row at a time while it is in cache.

    Each output element adds its terms in increasing f in float32, as _sketch does, so out is
    the same to the bit. With `center`, acc[j] += out[i, j] for each row i in order, as
    _add_rows does over the sketched rows.
    """
    n, d = e.shape
    k = out.shape[1]
    w0 = min(k, d)
    for i in range(n):
        ei = e[i]
        oi = out[i]
        for j in range(w0):
            oi[j] = ei[j] * signs[j]
        for j in range(w0, k):
            oi[j] = 0.0
        # Loops over 1-d slices, so each inner loop indexes from zero and vectorizes.
        j0 = k
        while j0 < d:
            w = min(k, d - j0)
            x = ei[j0:j0 + w]
            sg = signs[j0:j0 + w]
            o = oi[:w]
            for j in range(w):
                o[j] += x[j] * sg[j]
            j0 += k
        if center:
            for j in range(k):
                acc[j] += oi[j]


def prepare(embs: Sequence[np.ndarray], center: bool = True, diag: np.ndarray | None = None,
            sketch_dim: int = 0):
    """Centre (optionally) and L2-normalise every residue vector into one float32 X.

    Float32 embeddings are read twice and X written once: the column sums (only when
    centring), then per row block of about 1 MiB the centred copy, its row norms and the
    divide while the block is in cache. The column sums add the rows in order from zero in
    float32 and divide by the row count, as X.mean(0) does, and each row's sum of squares
    is np.add.reduce over the row, as in np.linalg.norm, so X is the same to the bit as
    centring and normalising the concatenation. Other inputs are concatenated to float32
    first. If `diag` is given, it receives each row's X[i] . X[i] (np.einsum, as in
    reciprocal_best_hits) while the row is in cache. If `sketch_dim` > 0 and the embeddings
    are wider than it, each residue is first reduced to `sketch_dim` features by `_sketch`,
    and the centring and normalising happen in that width.
    """
    fused = False
    if sketch_dim > 0 and len(embs) and all(np.ndim(e) == 2 for e in embs):
        widths = {np.shape(e)[1] for e in embs}
        if len(widths) == 1 and widths.pop() > sketch_dim:
            if all(isinstance(e, np.ndarray) and e.dtype == np.float32 for e in embs):
                fused = True
            else:
                embs = [_sketch(e, sketch_dim) for e in embs]
    lens = np.array([len(e) for e in embs])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    mu = None
    if fused:
        # Sketch each source straight into X (and its column sums), then centre and
        # normalise X in place, in the sketched width.
        X = np.empty((int(offsets[-1]), sketch_dim), dtype=np.float32)
        srcs = [X]
        signs = _sketch_signs(embs[0].shape[1])
        acc = np.zeros(sketch_dim, dtype=np.float32)
        for e, a, b in zip(embs, offsets[:-1], offsets[1:]):
            _sketch_into(e, signs, X[a:b], acc, center)
        if center:
            mu = X.mean(0) if len(X) == 0 else acc
            if len(X):
                np.true_divide(mu, np.intp(len(X)), out=mu, casting="unsafe")
    elif len(embs) and all(isinstance(e, np.ndarray) and e.dtype == np.float32 and e.ndim == 2
                           and e.shape[1] == embs[0].shape[1] for e in embs):
        srcs = list(embs)
        X = np.empty((int(offsets[-1]), embs[0].shape[1]), dtype=np.float32)
    else:
        X = np.concatenate(embs, dtype=np.float32)
        srcs = [X]
    n, d = X.shape
    if center and not fused:
        if n == 0:
            mu = X.mean(0)
        else:
            mu = np.zeros(d, dtype=np.float32)
            for e in srcs:
                _add_rows(mu, e)
            np.true_divide(mu, np.intp(n), out=mu, casting="unsafe")
    step = max(1, (1 << 20) // (4 * max(d, 1)))
    buf = np.empty((min(step, max(n, 1)), d), dtype=np.float32)
    # np.einsum takes another summation path for a single row than for two or more,
    # so the diagonal is written over spans of at least two rows, as over all of X.
    A = dstart = 0
    for e in srcs:
        for a in range(0, len(e), step):
            src = e[a:a + step]
            B = A + len(src)
            blk = X[A:B]
            if mu is not None:
                np.subtract(src, mu, out=blk)
            elif e is not X:
                blk[...] = src
            b = buf[:len(blk)]
            np.square(blk, out=b)
            nrm = np.sqrt(np.add.reduce(b, axis=1, keepdims=True))
            nrm += 1e-9
            blk /= nrm
            if diag is not None and B - dstart >= 2:
                span = X[dstart:B]
                np.einsum("ij,ij->i", span, span, out=diag[dstart:B])
                dstart = B
            A = B
    if diag is not None and dstart < n:
        s = dstart - 1 if n >= 2 else dstart
        np.einsum("ij,ij->i", X[s:n], X[s:n], out=diag[s:n])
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


@numba.njit(cache=True, error_model="numpy")
def _zscore_best_kernel(B, r0, c0, Li, Lj):
    """argmax(1), argmax(0) of the z-scores (S - mean_r) / sd_r + (S - mean_c) / sd_c
    of S = B[r0:r0 + Li, c0:c0 + Lj], and whether any z-score was NaN (the picks are
    then not numpy's). Two passes over S and no (Li, Lj) temporary: the first sums
    each row and column and their squares in float64 (mean and std from the moments),
    the second forms each row's z-scores in float32 and updates the row and column
    maxima; ties go to the first index. The scores equal zscore_rows_cols' up to
    rounding and a factor 2, which no argmax sees."""
    cs = np.zeros(Lj, np.float64)
    cq = np.zeros(Lj, np.float64)
    ra = np.empty(Li, np.float32)
    rm = np.empty(Li, np.float32)
    for i in range(Li):
        row = B[r0 + i, c0:c0 + Lj]
        # Four independent row sums, so the adds do not wait on one another.
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        j = 0
        while j + 4 <= Lj:
            a0 = np.float64(row[j])
            a1 = np.float64(row[j + 1])
            a2 = np.float64(row[j + 2])
            a3 = np.float64(row[j + 3])
            s0 += a0
            s1 += a1
            s2 += a2
            s3 += a3
            q0 += a0 * a0
            q1 += a1 * a1
            q2 += a2 * a2
            q3 += a3 * a3
            j += 4
        while j < Lj:
            a0 = np.float64(row[j])
            s0 += a0
            q0 += a0 * a0
            j += 1
        for j in range(Lj):
            v = np.float64(row[j])
            cs[j] += v
            cq[j] += v * v
        m = ((s0 + s1) + (s2 + s3)) / Lj
        var = ((q0 + q1) + (q2 + q3)) / Lj - m * m
        ra[i] = np.float32(1.0 / (np.sqrt(max(var, 0.0)) + 1e-9))
        rm[i] = np.float32(m)
    ca = np.empty(Lj, np.float32)
    cm = np.empty(Lj, np.float32)
    for j in range(Lj):
        m = cs[j] / Li
        var = cq[j] / Li - m * m
        ca[j] = np.float32(1.0 / (np.sqrt(max(var, 0.0)) + 1e-9))
        cm[j] = np.float32(m)
    row_best = np.zeros(Li, np.int64)
    col_best = np.zeros(Lj, np.int64)
    cmax = np.full(Lj, -np.inf, np.float32)
    z = np.empty(Lj, np.float32)
    nan = False
    for i in range(Li):
        row = B[r0 + i, c0:c0 + Lj]
        m = rm[i]
        a = ra[i]
        for j in range(Lj):
            v = row[j]
            zz = (v - m) * a + (v - cm[j]) * ca[j]
            z[j] = zz
            nan |= zz != zz
            c = cmax[j]
            gt = zz > c
            cmax[j] = zz if gt else c
            col_best[j] = i if gt else col_best[j]
        # The row maximum in four lanes, then its first index.
        m0 = z[0]
        m1 = m0
        m2 = m0
        m3 = m0
        j = 1
        while j + 4 <= Lj:
            x0 = z[j]
            x1 = z[j + 1]
            x2 = z[j + 2]
            x3 = z[j + 3]
            m0 = x0 if x0 > m0 else m0
            m1 = x1 if x1 > m1 else m1
            m2 = x2 if x2 > m2 else m2
            m3 = x3 if x3 > m3 else m3
            j += 4
        while j < Lj:
            x0 = z[j]
            m0 = x0 if x0 > m0 else m0
            j += 1
        m0 = m1 if m1 > m0 else m0
        m2 = m3 if m3 > m2 else m2
        rmax = m2 if m2 > m0 else m0
        rb = 0
        while rb < Lj - 1 and z[rb] != rmax:
            rb += 1
        row_best[i] = rb
    return row_best, col_best, nan


def _zscore_best(B: np.ndarray, r0: int, c0: int, Li: int, Lj: int):
    """(argmax(1), argmax(0)) of zscore_rows_cols(B[r0:r0 + Li, c0:c0 + Lj]) for a
    C-contiguous float32 B, without materialising the z-scores; a block whose z-scores
    hold a NaN goes through numpy, whose argmax picks the first NaN."""
    row_best, col_best, nan = _zscore_best_kernel(B, r0, c0, Li, Lj)
    if nan:
        T = zscore_rows_cols(B[r0:r0 + Li, c0:c0 + Lj])
        return T.argmax(1), T.argmax(0)
    return row_best, col_best


def _fill_upper_blocks(X: np.ndarray, offsets: np.ndarray, G: np.ndarray) -> None:
    """Write every between-sequence block above the diagonal of G = X @ X.T.

    The sequence list is split in two at the boundary nearest half its residues; one
    product fills the block between the halves, and each half is split again. Each
    product has two long operands, so X is read about log2(n) times rather than once
    per sequence.
    """
    stack = [(0, len(offsets) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2:
            continue
        mid = (offsets[lo] + offsets[hi]) / 2
        m = lo + 1 + int(np.argmin(np.abs(offsets[lo + 1:hi] - mid)))
        a, b, c = offsets[lo], offsets[m], offsets[hi]
        np.matmul(X[a:b], X[b:c].T, out=G[a:b, b:c])
        stack.append((m, hi))
        stack.append((lo, m))


def reciprocal_best_hits(X: np.ndarray, offsets: np.ndarray, colinear: bool = True,
                         smooth: int = 0, zscore: bool = False, gram: Gram | None = None,
                         fill_diag: bool = True):
    """Return arrays (g1, g2, weight) of RBH edges between all sequence pairs.

    Best hits are picked on the (optionally z-scored and diagonally smoothed) similarity;
    edge weights are always the raw cosine similarity. If `gram` is given, the pairwise
    similarities are also stored in it (both triangles, plus the diagonal unless
    `fill_diag` is false because prepare already wrote it).
    """
    n = len(offsets) - 1
    g1s, g2s, ws = [], [], []
    if gram is not None:
        G = gram.G
        if fill_diag:
            np.einsum("ij,ij->i", X, X, out=G.reshape(-1)[::len(X) + 1])
        _fill_upper_blocks(X, offsets, G)
        for i in range(n - 1):
            G[offsets[i + 1]:, offsets[i]:offsets[i + 1]] = \
                G[offsets[i]:offsets[i + 1], offsets[i + 1]:].T
    for i in range(n):
        if gram is not None:
            S_all = G[offsets[i]:offsets[i + 1], offsets[i + 1]:]
        else:
            S_all = X[offsets[i]:offsets[i + 1]] @ X[offsets[i + 1]:].T
        # z-scores without smoothing on float32 go through one kernel per pair; it picks
        # the same best hits as the numpy path below up to rounding (its moments are
        # summed in another order), which every other setting takes.
        base = G if gram is not None else S_all
        fused_ok = (zscore and smooth <= 0 and base.dtype == np.float32
                    and base.flags.c_contiguous)
        for j in range(i + 1, n):
            fused = fused_ok and S_all.shape[0] > 0 and offsets[j + 1] > offsets[j]
            c0 = offsets[j] - offsets[i + 1]
            S = S_all[:, c0:offsets[j + 1] - offsets[i + 1]]
            if fused:
                if gram is not None:
                    row_best, col_best = _zscore_best(G, offsets[i], offsets[j], *S.shape)
                else:
                    row_best, col_best = _zscore_best(S_all, 0, c0, *S.shape)
            else:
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
    g1 = np.asarray(g1, dtype=np.int64)
    g2 = np.asarray(g2, dtype=np.int64)
    w64 = np.asarray(w, dtype=np.float64)        # the floats of w.tolist()
    G = igraph.Graph(n=n_res, edges=np.column_stack([g1, g2]), directed=False)
    G.es["weight"] = w64.tolist()

    # A column's score is the sum of the weights of the edges between its residues, added
    # one by one in the order G.subgraph(nodes) lists them: G's edge order when the nodes
    # are more than half of G, otherwise by larger then smaller end (igraph's two
    # induced-subgraph methods). Both orders are taken from the edge arrays once, for
    # every component or walktrap part at a time; a graph with loops or repeated edges
    # (never built by reciprocal_best_hits) sums each candidate's subgraph instead.
    lo, hi = np.minimum(g1, g2), np.maximum(g1, g2)
    by_end = np.lexsort((lo, hi))
    simple = (not np.any(lo == hi)
              and not np.any((np.diff(hi[by_end]) == 0) & (np.diff(lo[by_end]) == 0)))

    def inside_sums(vlabel, sizes):
        a = vlabel[g1]
        inside = (a >= 0) & (a == vlabel[g2])
        in_order = np.bincount(a[inside], weights=w64[inside], minlength=len(sizes))
        ins = inside[by_end]
        by_ends = np.bincount(a[by_end][ins], weights=w64[by_end][ins], minlength=len(sizes))
        return np.where(np.asarray(sizes, dtype=np.float64) / n_res > 0.5, in_order, by_ends)

    def finish(nodes, score):
        if len(nodes) < min_size:
            return None
        if len(set(seq_of[nodes])) < len(nodes):
            nodes = _dedup(nodes, G, seq_of)
            if len(nodes) < min_size:
                return None
            score = None
        if score is None:
            score = sum(G.subgraph(nodes).es["weight"])
        return score, {int(seq_of[g]): int(g) for g in nodes}

    comps = G.connected_components()
    todo = []                                    # (nodes, component or -1, part or -1)
    part_of = np.full(n_res, -1, dtype=np.int64)
    part_sizes = []
    for k, comp in enumerate(comps):
        if len(comp) < min_size:
            continue
        if len(set(seq_of[comp])) == len(comp):
            todo.append((comp, k, -1))
        else:
            sub = G.subgraph(comp)
            parts = sub.community_walktrap(weights="weight", steps=3).as_clustering()
            for part in parts:
                nodes = [comp[v] for v in part]
                q = len(part_sizes)
                part_sizes.append(len(nodes))
                part_of[nodes] = q
                todo.append((nodes, -1, q))

    comp_score = part_score = None
    if simple:
        comp_score = inside_sums(np.asarray(comps.membership, dtype=np.int64), comps.sizes())
        part_score = inside_sums(part_of, part_sizes)
    out = []
    for nodes, k, q in todo:
        score = None
        if simple:
            score = float(comp_score[k]) if k >= 0 else float(part_score[q])
        col = finish(nodes, score)
        if col:
            out.append(col)
    return out


# ---------------------------------------------------------------- 4. ordering

class OrderGraph:
    """Columns accepted so far; each sequence induces a chain over the columns it is in.

    Every accepted column also carries a label, and the labels are a topological order of
    the graph (Pearce-Kelly dynamic topological ordering): a candidate whose predecessors
    are all labelled below its successors cannot close a cycle and is accepted at once;
    otherwise only the columns labelled between the two are searched, and are relabelled
    when the candidate is accepted. The decisions are those of a full reachability search.
    """

    _GAP = 1 << 30

    def __init__(self, n_seqs: int, pos_of: np.ndarray):
        self.pos_of = pos_of
        self.cols: list[dict[int, int]] = []
        self.chain_pos = [[] for _ in range(n_seqs)]   # sorted residue positions per sequence
        self.chain_col = [[] for _ in range(n_seqs)]   # matching column ids
        self.lab: list[int] = []        # label per column id, a topological order
        self.labels: list[int] = []     # every label, sorted
        # A residue position shared by two columns of one chain breaks the one-step
        # neighbour graph the labels rely on: from then on, every candidate takes the
        # full search.
        self._labelled = True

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

    def _step(self, cid: int, k_off: int):
        """Columns next to `cid` in each of its chains: k_off=1 after it, -1 before it."""
        out = []
        pos_of = self.pos_of
        for s, g in self.cols[cid].items():
            chain = self.chain_pos[s]
            k = bisect.bisect_left(chain, pos_of[g]) + k_off
            if 0 <= k < len(chain):
                out.append(self.chain_col[s][k])
        return out

    def _new_label(self, i: int) -> int:
        """A fresh label between labels[i - 1] and labels[i], inserted at index i."""
        L = self.labels
        if not L:
            v = 0
        else:
            gap = self._GAP
            lo = L[i - 1] if i > 0 else L[0] - 2 * gap
            hi = L[i] if i < len(L) else L[-1] + 2 * gap
            if hi - lo < 2:
                # Out of room: spread every label out again, keeping their order.
                for r, c in enumerate(sorted(range(len(self.lab)), key=self.lab.__getitem__)):
                    self.lab[c] = r * gap
                L[:] = [r * gap for r in range(len(L))]
                lo = L[i - 1] if i > 0 else L[0] - 2 * gap
                hi = L[i] if i < len(L) else L[-1] + 2 * gap
            v = (lo + hi) // 2
        L.insert(i, v)
        return v

    def _insert(self, members: dict[int, int], keys) -> int:
        cid = len(self.cols)
        self.cols.append(members)
        for (s, g), k in zip(members.items(), keys):
            self.chain_pos[s].insert(k, self.pos_of[g])
            self.chain_col[s].insert(k, cid)
        return cid

    def try_add(self, members: dict[int, int]) -> bool:
        if not self._labelled:
            return self._try_add_search(members)
        pos_of, lab = self.pos_of, self.lab
        preds, succs, keys = set(), set(), []
        for s, g in members.items():
            chain = self.chain_pos[s]
            p = pos_of[g]
            k = bisect.bisect_left(chain, p)
            if k < len(chain):
                if chain[k] == p:
                    self._labelled = False
                    return self._try_add_search(members)
                succs.add(self.chain_col[s][k])
            if k > 0:
                preds.add(self.chain_col[s][k - 1])
            keys.append(k)
        if preds & succs:
            return False
        ub = max(lab[c] for c in preds) if preds else None
        lb = min(lab[c] for c in succs) if succs else None
        if ub is None or lb is None or ub < lb:
            # Every predecessor is ordered before every successor: no cycle is possible.
            if ub is not None:
                i = bisect.bisect_right(self.labels, ub)
            elif lb is not None:
                i = bisect.bisect_left(self.labels, lb)
            else:
                i = len(self.labels)
            v = self._new_label(i)
            self._insert(members, keys)
            lab.append(v)
            return True
        # A cycle needs a path from a successor to a predecessor; every column on it is
        # labelled below the highest predecessor.
        fwd = {c for c in succs if lab[c] < ub}
        stack = list(fwd)
        while stack:
            for v in self._step(stack.pop(), 1):
                if v in preds:
                    return False
                if v not in fwd and lab[v] < ub:
                    fwd.add(v)
                    stack.append(v)
        bwd = {c for c in preds if lab[c] > lb}
        stack = list(bwd)
        while stack:
            for v in self._step(stack.pop(), -1):
                if v not in bwd and lab[v] > lb:
                    bwd.add(v)
                    stack.append(v)
        # Reorder: the columns reaching a predecessor, then the new one, then the columns
        # reached from a successor, in the labels they held plus one fresh label after ub.
        v = self._new_label(bisect.bisect_right(self.labels, ub))
        pool = sorted([lab[c] for c in bwd] + [lab[c] for c in fwd] + [v])
        cid = self._insert(members, keys)
        lab.append(v)
        moved = sorted(bwd, key=lab.__getitem__) + [cid] + sorted(fwd, key=lab.__getitem__)
        for c, l in zip(moved, pool):
            lab[c] = l
        return True

    def _try_add_search(self, members: dict[int, int]) -> bool:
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


# Completion on the Gram path, with the columns held as flat arrays:
#   mem[c, t]      residue of sequence t in column slot c, or -1
#   seqs_in[c, :size[c]]  the sequences of column c in insertion order (a GramColumn's dict order)
#   sq[c]          |sum of member vectors|^2, updated as GramColumn.add/remove do
#   order[:n_order]  the column slots in alignment order
# Sums of Gram entries are taken in float64 in member order; they agree with the GramColumn
# code (numpy's pairwise summation) to within rounding.

@numba.njit(cache=True)
def _gram_dot(G, g, mem, seqs_in, size, c):
    """GramColumn._dot: X[g] . (sum of column c's member vectors)."""
    acc = 0.0
    for p in range(size[c]):
        acc += np.float64(G[g, mem[c, seqs_in[c, p]]])
    return acc


@numba.njit(cache=True)
def _gram_remove(G, mem, seqs_in, size, sq, order, n_order, s, anchored, full, X, V, use_v):
    """Take sequence s out of every column (only its non-anchor residues unless `full`),
    then drop emptied columns. Returns the new number of columns. With `use_v`, V[c] (the
    sum of column c's member rows of X) loses the removed row."""
    k2 = 0
    for k in range(n_order):
        c = order[k]
        g = mem[c, s]
        if g >= 0 and (full or not anchored[g]):
            n = size[c]
            p = 0
            while seqs_in[c, p] != s:
                p += 1
            for q in range(p, n - 1):
                seqs_in[c, q] = seqs_in[c, q + 1]
            size[c] = n - 1
            mem[c, s] = -1
            sq[c] -= 2.0 * _gram_dot(G, g, mem, seqs_in, size, c) + np.float64(G[g, g])
            if use_v:
                for d in range(V.shape[1]):
                    V[c, d] -= X[g, d]
        if size[c] > 0:
            order[k2] = c
            k2 += 1
    return k2


@numba.njit(cache=True)
def _gram_place(G, mem, seqs_in, size, sq, order, n_order, n_used, s, seq_len, offset, tau, buf,
                X, V, use_v, S_all, use_s):
    """_place_runs on the flat arrays: place every unplaced residue of sequence s.

    Returns (n_order, n_used); new columns take slots n_used, n_used + 1, ...
    With `use_s`, s has no placed residue and S_all (seq_len, n_order) holds the scores of its
    one run against every column, already computed from the column sums V; otherwise the
    scores are summed from the members' Gram rows. With `use_v`, V is kept up to date.
    """
    acc = np.empty(max(seq_len, 1))
    col_of = np.full(seq_len, -1, np.int64)
    for k in range(n_order):
        g = mem[order[k], s]
        if g >= 0:
            col_of[g - offset] = k
    pos = 0
    while pos < seq_len:
        if col_of[pos] >= 0:
            pos += 1
            continue
        start = pos
        while pos < seq_len and col_of[pos] < 0:
            pos += 1
        end = pos                                   # run = residues [start, end)
        left = col_of[start - 1] if start > 0 else -1
        right = col_of[end] if end < seq_len else n_order
        ncand = right - left - 1
        L = end - start
        r0 = offset + start
        if ncand > 0 and use_s:
            match = _monotone_match(S_all)
        elif ncand > 0:
            # Gram.scores: G's cross-sequence blocks are exact transposes, so row h of a
            # member gives G[r, h] for every residue r of the run, read contiguously.
            S = np.empty((L, ncand))
            for j in range(ncand):
                c = order[left + 1 + j]
                h = mem[c, seqs_in[c, 0]]
                for i in range(L):
                    acc[i] = np.float64(G[h, r0 + i])
                for p in range(1, size[c]):
                    h = mem[c, seqs_in[c, p]]
                    for i in range(L):
                        acc[i] += np.float64(G[h, r0 + i])
                nrm = np.sqrt(max(sq[c], 0.0)) + 1e-9
                for i in range(L):
                    S[i, j] = acc[i] / nrm - tau
            match = _monotone_match(S)
        else:
            match = -np.ones(L, dtype=np.int64)
        # Rebuild the slice between the flanking columns, inserting new columns for
        # unmatched residues right after the last column used by s.
        nb = 0
        kk = 0
        for i in range(L):
            m = match[i]
            r = r0 + i
            if m >= 0:
                for q in range(kk, m + 1):
                    buf[nb] = order[left + 1 + q]
                    nb += 1
                c = order[left + 1 + m]
                sq[c] += 2.0 * _gram_dot(G, r, mem, seqs_in, size, c) + np.float64(G[r, r])
                if use_v:
                    for d in range(V.shape[1]):
                        V[c, d] += X[r, d]
                mem[c, s] = r
                seqs_in[c, size[c]] = s
                size[c] += 1
                kk = m + 1
            else:
                c = n_used
                n_used += 1
                mem[c, s] = r
                seqs_in[c, 0] = s
                size[c] = 1
                sq[c] = np.float64(G[r, r])
                if use_v:
                    for d in range(V.shape[1]):
                        V[c, d] = X[r, d]
                buf[nb] = c
                nb += 1
        for q in range(kk, ncand):
            buf[nb] = order[left + 1 + q]
            nb += 1
        delta = nb - ncand                          # >= 0: the slice keeps every candidate
        for k in range(n_order - 1, right - 1, -1):
            order[k + delta] = order[k]
        for q in range(nb):
            order[left + 1 + q] = buf[q]
        n_order += delta
        # s's later residues sit in columns after the slice, so they shift by delta
        for p in range(end, seq_len):
            if col_of[p] >= 0:
                col_of[p] += delta
    return n_order, n_used


def _gram_flat(members: list[dict[int, int]], n_seqs: int, n_res: int, passes: int):
    """Flat arrays for `members` (one dict per column, in order), with room for every
    column placement and refinement can add: each placement adds <= seq_len columns."""
    n_init = len(members)
    cap = n_init + n_res * passes + 1
    mem = np.full((cap, n_seqs), -1, dtype=np.int64)
    seqs_in = np.zeros((cap, n_seqs), dtype=np.int64)
    size = np.zeros(cap, dtype=np.int64)
    anchored = np.zeros(max(n_res, 1), dtype=np.bool_)
    for c, m in enumerate(members):
        for p, (t, g) in enumerate(m.items()):
            mem[c, t] = g
            seqs_in[c, p] = t
            anchored[g] = True
        size[c] = len(m)
    return mem, seqs_in, size, np.zeros(cap), anchored


@numba.njit(cache=True)
def _gram_col_stats(G, mem, seqs_in, size, n_cols, sq, frac, fit):
    """GramColumn.__init__'s sq for columns 0..n_cols-1, and processing_order's per-sequence
    sums over those columns' members: frac[t] += 1 and fit[t] += the member's cosine with
    its column's centroid (GramColumn.member_cos)."""
    rows = np.empty(seqs_in.shape[1])
    for c in range(n_cols):
        n = size[c]
        tot = 0.0
        for p in range(n):
            g = mem[c, seqs_in[c, p]]
            acc = 0.0
            for q in range(n):
                acc += np.float64(G[g, mem[c, seqs_in[c, q]]])
            rows[p] = acc
            tot += acc
        sq[c] = tot
        nrm = np.sqrt(max(tot, 0.0)) + 1e-9
        for p in range(n):
            t = seqs_in[c, p]
            frac[t] += 1.0
            fit[t] += rows[p] / nrm


def _order_by_fit(frac: np.ndarray, fit: np.ndarray, offsets: np.ndarray,
                  seqs: Sequence[str]) -> list[int]:
    """processing_order's sort, from its per-sequence member counts and cosine sums."""
    fit = fit / np.maximum(frac, 1)
    frac = frac / np.diff(offsets)
    return sorted(range(len(frac)), key=lambda s: (-round(frac[s], 6), -round(fit[s], 6), seqs[s]))


@numba.njit(cache=True)
def _column_sums(X, mem, seqs_in, size, n_cols, V):
    """V[c] = the sum of column c's member rows of X, for columns 0..n_cols-1."""
    for c in range(n_cols):
        for d in range(V.shape[1]):
            V[c, d] = 0.0
        for p in range(size[c]):
            g = mem[c, seqs_in[c, p]]
            for d in range(V.shape[1]):
                V[c, d] += X[g, d]


def _gram_complete_flat(G, mem, seqs_in, size, sq, anchored, n_init, offsets, tau,
                        seq_order, rounds, refine, X=None):
    """complete() after processing_order on the flat arrays; returns (cols, n_order).

    Given the residue matrix X, a sequence with no placed residue is scored against every
    column as one product of its rows with the columns' member sums V (one k-wide dot per
    residue and column, whatever the member count), in place of summing one Gram row segment
    per member. V takes len(size) x k floats, so it is kept only when that is no more than the
    Gram's n_res x n_res.
    """
    cap = len(size)
    cols = np.empty(cap, dtype=np.int64)
    cols[:n_init] = np.arange(n_init)
    buf = np.empty(cap, dtype=np.int64)
    n_order = n_used = n_init
    n_res = int(offsets[-1])
    use_v = X is not None and cap * X.shape[1] <= n_res * n_res
    if use_v:
        X = np.ascontiguousarray(X, dtype=np.float32)
        V = np.empty((cap, X.shape[1]), dtype=np.float32)
        _column_sums(X, mem, seqs_in, size, n_init, V)
    else:
        X = V = np.zeros((1, 1), dtype=np.float32)
    no_s = np.zeros((1, 1))

    def place(s):
        L, off = int(offsets[s + 1] - offsets[s]), int(offsets[s])
        S_all, use_s = no_s, False
        if use_v and n_order > 0 and not (mem[cols[:n_order], s] >= 0).any():
            c = cols[:n_order]
            nrm = np.sqrt(np.maximum(sq[c], 0.0)) + 1e-9
            S_all = (X[off:off + L] @ V[c].T) / nrm - tau
            use_s = True
        return _gram_place(G, mem, seqs_in, size, sq, cols, n_order, n_used, s, L, off,
                           float(tau), buf, X, V, use_v, S_all, use_s)

    for s in seq_order:
        n_order, n_used = place(s)
    if refine != "none":
        full = refine != "free"
        for r in range(rounds):
            before = mem[cols[:n_order]]
            for s in seq_order:
                n_order = _gram_remove(G, mem, seqs_in, size, sq, cols, n_order, s, anchored, full,
                                       X, V, use_v)
                n_order, n_used = place(s)
            if np.array_equal(mem[cols[:n_order]], before):
                log.debug("refinement converged after %d rounds", r + 1)
                break
    return cols, n_order


def _gram_columns(gram: Gram, mem, seqs_in, size, sq, cols, n_order) -> list["GramColumn"]:
    out = []
    for c in cols[:n_order].tolist():
        col = GramColumn.__new__(GramColumn)
        col.members = {t: int(mem[c, t]) for t in seqs_in[c, :size[c]].tolist()}
        col.sq = float(sq[c])
        col.gram = gram
        out.append(col)
    return out


def _complete_gram(order: list["GramColumn"], offsets: np.ndarray, gram: Gram, tau: float,
                   seq_order: list[int], rounds: int, refine: str) -> list["GramColumn"]:
    """complete() after processing_order, on flat arrays; returns new GramColumns."""
    passes = 1 + (rounds if refine != "none" else 0)
    mem, seqs_in, size, sq, anchored = _gram_flat([c.members for c in order], len(offsets) - 1,
                                                  int(offsets[-1]), passes)
    for c, col in enumerate(order):
        sq[c] = col.sq
    cols, n_order = _gram_complete_flat(gram.G, mem, seqs_in, size, sq, anchored, len(order),
                                        offsets, tau, seq_order, rounds, refine)
    return _gram_columns(gram, mem, seqs_in, size, sq, cols, n_order)


@numba.njit(cache=True)
def _gram_merge(G, mem, seqs_in, size, sq, cols, n_order, threshold):
    """merge_adjacent on the flat arrays; compacts cols in place and returns the new n_order."""
    while True:
        sims = np.empty(max(n_order - 1, 0))
        ok = np.zeros(max(n_order - 1, 0), dtype=np.bool_)
        for k in range(n_order - 1):
            a = cols[k]
            b = cols[k + 1]
            disjoint = True
            for q in range(size[b]):
                if mem[a, seqs_in[b, q]] >= 0:
                    disjoint = False
                    break
            if not disjoint:
                continue
            dot = 0.0
            for p in range(size[a]):
                g = mem[a, seqs_in[a, p]]
                for q in range(size[b]):
                    dot += np.float64(G[g, mem[b, seqs_in[b, q]]])
            na = np.sqrt(max(sq[a], 0.0)) + 1e-9
            nb = np.sqrt(max(sq[b], 0.0)) + 1e-9
            sims[k] = dot / (na * nb)
            ok[k] = True
        ks = np.flatnonzero(ok)
        # merge_adjacent's sorted((sim, k), reverse=True): sim descending, then k descending
        srt = ks[np.argsort(sims[ks], kind="mergesort")[::-1]]
        alive = np.ones(n_order, dtype=np.bool_)
        changed = False
        for k in srt:
            if sims[k] < threshold:
                break
            if not (alive[k] and alive[k + 1]):
                continue
            a = cols[k]
            b = cols[k + 1]
            disjoint = True
            for q in range(size[b]):
                if mem[a, seqs_in[b, q]] >= 0:
                    disjoint = False
                    break
            if not disjoint:
                continue
            for q in range(size[b]):
                t = seqs_in[b, q]
                g = mem[b, t]
                sq[a] += 2.0 * _gram_dot(G, g, mem, seqs_in, size, a) + np.float64(G[g, g])
                mem[a, t] = g
                seqs_in[a, size[a]] = t
                size[a] += 1
            alive[k + 1] = False
            changed = True
        if not changed:
            return n_order
        k2 = 0
        for k in range(n_order):
            if alive[k]:
                cols[k2] = cols[k]
                k2 += 1
        n_order = k2


def _align_gram(anchors: list[dict[int, int]], offsets: np.ndarray, gram: Gram, p: "Params",
                seqs: Sequence[str], X: np.ndarray | None = None) -> list["GramColumn"]:
    """complete() and merge_adjacent() on the Gram path, with the columns kept as flat arrays
    from the anchors to the merged result; GramColumns are built for the final columns only."""
    n = len(offsets) - 1
    rounds, refine = p.refine_rounds, p.refine
    passes = 1 + (rounds if refine != "none" else 0)
    mem, seqs_in, size, sq, anchored = _gram_flat(anchors, n, int(offsets[-1]), passes)
    frac, fit = np.zeros(n), np.zeros(n)
    _gram_col_stats(gram.G, mem, seqs_in, size, len(anchors), sq, frac, fit)
    seq_order = _order_by_fit(frac, fit, offsets, seqs)
    cols, n_order = _gram_complete_flat(gram.G, mem, seqs_in, size, sq, anchored, len(anchors),
                                        offsets, p.match_threshold, seq_order, rounds, refine, X)
    n_order = _gram_merge(gram.G, mem, seqs_in, size, sq, cols, n_order, float(p.merge_threshold))
    return _gram_columns(gram, mem, seqs_in, size, sq, cols, n_order)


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
    return _order_by_fit(frac, fit, offsets, seqs)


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
    if isinstance(X, Gram):
        order[:] = _complete_gram(order, offsets, X, tau, seq_order, rounds, refine)
        return order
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

    # Keep the pairwise similarities for the completion steps when they fit in memory;
    # prepare writes the Gram diagonal while each block of X is in cache.
    n_res = sum(len(e) for e in embs)
    gram = Gram(n_res) if Gram.fits(n_res) else None
    diag = None if gram is None else gram.G.reshape(-1)[::n_res + 1]
    width = np.shape(embs[0])[1] if np.ndim(embs[0]) == 2 else 0
    X, offsets = prepare(embs, p.center, diag=diag,
                         sketch_dim=sketch_width(p.sketch_dim, n_res, width))
    seq_of = np.repeat(np.arange(n), np.diff(offsets))
    pos_of = np.arange(len(X)) - offsets[seq_of]

    edges = reciprocal_best_hits(X, offsets, smooth=p.smooth, zscore=p.zscore, gram=gram,
                                 fill_diag=diag is None)
    min_size = int(n * p.min_anchor_frac) + 1 if n > 2 else 2
    cands = candidate_columns(edges, len(X), seq_of, min_size)
    anchors = order_columns(cands, n, pos_of)
    log.info("%d anchor columns from %d candidates", len(anchors), len(cands))

    if gram is None:
        order = [Column(dict(m), X) for m in anchors]
        order = complete(order, offsets, X, p.match_threshold, seqs, p.refine_rounds, p.refine)
        order = merge_adjacent(order, X, p.merge_threshold)
    else:
        order = _align_gram([dict(m) for m in anchors], offsets, gram, p, seqs, X)
    rows = to_rows(order, seqs, offsets)
    for s, r in enumerate(rows):
        assert r.replace("-", "") == seqs[s]
    return rows
