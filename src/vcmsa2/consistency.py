"""Embedding consistency of an alignment's columns.

Works for any alignment of the embedded sequences (vcmsa2's own, or e.g. MAFFT's).
Embeddings are normalised as in vcmsa2.align (centred over the set, L2-normalised), so
the scores are cosine similarities on the same scale the aligner uses.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .align import prepare

GAPS = "-."


def residue_index(rows: Sequence[str], offsets: np.ndarray) -> np.ndarray:
    """(n_seqs, n_cols) array of global residue indices, -1 at gaps."""
    idx = np.full((len(rows), len(rows[0])), -1)
    for s, row in enumerate(rows):
        is_res = np.array([ch not in GAPS for ch in row])
        idx[s, is_res] = offsets[s] + np.arange(is_res.sum())
    return idx


def column_consistency(rows: Sequence[str], embs: Sequence[np.ndarray], center: bool = True):
    """Score every column and every residue.

    Returns
      residue: (n_seqs, n_cols) mean cosine of each residue to the other residues in its
               column (NaN at gaps and in columns with a single residue)
      column:  (n_cols,) mean pairwise cosine within each column (NaN if < 2 residues)
      count:   (n_cols,) number of residues in each column
    """
    if len({len(r) for r in rows}) != 1:
        raise ValueError("alignment rows have different lengths")
    for s, (row, e) in enumerate(zip(rows, embs)):
        n_res = sum(ch not in GAPS for ch in row)
        if n_res != len(e):
            raise ValueError(f"row {s} has {n_res} residues but {len(e)} embeddings")

    X, offsets = prepare(embs, center)
    idx = residue_index(rows, offsets)
    n, L = idx.shape
    residue = np.full((n, L), np.nan)
    column = np.full(L, np.nan)
    count = (idx >= 0).sum(0)
    for c in np.flatnonzero(count >= 2):
        members = np.flatnonzero(idx[:, c] >= 0)
        V = X[idx[members, c]]
        S = V @ V.T
        off_diag = S.sum(1) - np.diag(S)
        k = len(members)
        residue[members, c] = off_diag / (k - 1)
        column[c] = off_diag.sum() / (k * (k - 1))
    return residue, column, count


def _q8(a: np.ndarray) -> np.ndarray:
    """Cosines in [-1, 1] as uint8 (steps of 1/127.5); NaN becomes -1."""
    return np.rint((np.clip(np.nan_to_num(a, nan=-1.0), -1, 1) + 1) * 127.5).astype(np.uint8)


def column_detail(rows: Sequence[str], embs: Sequence[np.ndarray], center: bool = True,
                  max_values: int = 4_000_000) -> dict:
    """Per-column detail for the HTML inspector.

    Returns a dict with
      alt_col:   (n_seqs, n_cols) for each residue, the other column whose residues it is on
                 average most similar to (-1 at gaps or if there is no other column)
      alt_score: (n_seqs, n_cols) its mean cosine to that column's residues (NaN where alt_col is -1)
      profile:   uint8 (n_residues, n_cols), each residue's mean cosine to the residues of every
                 column (its own column leaves itself out, so it equals the residue score), in
                 sequence order, quantised by `_q8`; None if larger than `max_values`
      pair:      uint8, for each column with >= 2 residues in order, its k x k cosine matrix
                 (members in sequence order, row-major), quantised by `_q8`; None if the
                 matrices together are larger than `max_values`
    No alignment-order constraint is applied to alt_col: it is a diagnostic, not a proposal.
    """
    X, offsets = prepare(embs, center)
    idx = residue_index(rows, offsets)
    n, L = idx.shape
    N = len(X)
    present = idx >= 0
    count = present.sum(0)
    col_of = np.empty(N, dtype=np.int64)
    col_of[idx[present]] = np.nonzero(present)[1]
    seq_of = np.empty(N, dtype=np.int64)
    seq_of[idx[present]] = np.nonzero(present)[0]

    C = np.zeros((L, X.shape[1]), dtype=np.float32)
    keep_pair = int((count[count >= 2].astype(np.int64) ** 2).sum()) <= max_values
    pair = []
    for c in range(L):
        V = X[idx[present[:, c], c]]
        C[c] = V.sum(0)
        if keep_pair and len(V) >= 2:
            pair.append(_q8(V @ V.T).ravel())

    keep_profile = N * L <= max_values
    profile = np.empty((N, L), dtype=np.uint8) if keep_profile else None
    alt_col = np.full((n, L), -1, dtype=np.int64)
    alt_score = np.full((n, L), np.nan)
    step = max(1, 2_000_000 // max(L, 1))
    for a in range(0, N, step):
        r = np.arange(a, min(a + step, N))
        own = col_of[r]
        P = (X[r] @ C.T).astype(np.float64)
        k = count[own]
        own_score = np.where(k > 1, (P[r - a, own] - 1.0) / np.maximum(k - 1, 1), np.nan)
        P /= np.maximum(count, 1)
        P[:, count == 0] = np.nan
        P[r - a, own] = own_score
        if keep_profile:
            profile[r] = _q8(P)
        if L > 1:
            P[r - a, own] = -np.inf
            best = np.nanargmax(np.where(np.isnan(P), -np.inf, P), axis=1)
            alt_col[seq_of[r], own] = best
            alt_score[seq_of[r], own] = P[r - a, best]
    return {"alt_col": alt_col, "alt_score": alt_score, "profile": profile,
            "pair": np.concatenate(pair) if keep_pair and pair else (np.zeros(0, np.uint8) if keep_pair else None)}


def format_column_tsv(column: np.ndarray, count: np.ndarray, residue: np.ndarray, n_seqs: int) -> str:
    lines = ["column\tn_residues\toccupancy\tmean_cosine\tmin_residue_cosine"]
    for c in range(len(column)):
        has = not np.isnan(column[c])
        lines.append("\t".join([
            str(c + 1), str(count[c]), f"{count[c] / n_seqs:.3f}",
            f"{column[c]:.4f}" if has else "NA",
            f"{np.nanmin(residue[:, c]):.4f}" if has else "NA"]))
    return "\n".join(lines) + "\n"
