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


def format_column_tsv(column: np.ndarray, count: np.ndarray, residue: np.ndarray, n_seqs: int) -> str:
    lines = ["column\tn_residues\toccupancy\tmean_cosine\tmin_residue_cosine"]
    for c in range(len(column)):
        has = not np.isnan(column[c])
        lines.append("\t".join([
            str(c + 1), str(count[c]), f"{count[c] / n_seqs:.3f}",
            f"{column[c]:.4f}" if has else "NA",
            f"{np.nanmin(residue[:, c]):.4f}" if has else "NA"]))
    return "\n".join(lines) + "\n"
