"""Figures from a compare.py table (mafft / old / v2 columns).

usage: python benchmarks/plot_results.py benchmarks/results/balibase_bbs_le2700.tsv benchmarks/figures
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = [("mafft", "MAFFT L-INS-i", "#2a78d6"),
           ("old", "vcmsa v1 + ESM++", "#eb6834"),
           ("v2", "vcmsa2 + ESM++", "#1baf7a")]
INK, MUTED, GRID = "#1a1a19", "#6b6a64", "#e4e3de"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def load(path):
    lines = [l.rstrip("\n").split("\t") for l in open(path)]
    header = lines[0]
    rows = [l for l in lines[1:] if l[0].startswith("BBS")]
    data = {h: np.array([float(r[i]) for r in rows]) for i, h in enumerate(header) if i}
    data["rv"] = np.array(["RV" + r[0][3:5] for r in rows])
    return data


def mean_bars(d, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, metric in zip(axes, ["SP", "TC"]):
        x = np.arange(2)
        w = 0.26
        for k, (m, label, color) in enumerate(METHODS):
            vals = [d[f"{m}_{metric}"][d["rv"] == rv].mean() for rv in ("RV11", "RV12")]
            bars = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=8.5, color=INK)
        n11, n12 = (d["rv"] == "RV11").sum(), (d["rv"] == "RV12").sum()
        ax.set_xticks(x, [f"RV11 (<20% id)\nn={n11}", f"RV12 (20-40% id)\nn={n12}"])
        ax.set_title(f"Mean {metric} score (core blocks)", color=INK, loc="left", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.02, "BAliBASE 3 BBS sets with at most 2,700 residues. vcmsa2 was tuned on RV11.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def paired(d, out, metric="SP"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, other in zip(axes, ["mafft", "old"]):
        label = dict((m, l) for m, l, _ in METHODS)[other]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", zorder=1)
        # RV set is a secondary distinction: shape + fill, kept neutral so the method colours
        # in the other figure keep their meaning
        for rv, face, marker in [("RV11 (<20% id)", "#3d3c38", "o"), ("RV12 (20-40% id)", "none", "s")]:
            sel = d["rv"] == rv[:4]
            ax.scatter(d[f"{other}_{metric}"][sel], d[f"v2_{metric}"][sel], s=34, facecolor=face,
                       edgecolor="#3d3c38" if face == "none" else "white", marker=marker,
                       linewidth=1.2, label=rv, zorder=2)
        y, x = d[f"v2_{metric}"], d[f"{other}_{metric}"]
        win, loss = (y > x + 0.01).sum(), (y < x - 0.01).sum()
        ax.text(0.03, 0.97, f"vcmsa2 better: {win}", transform=ax.transAxes, va="top", color=INK, fontsize=9)
        ax.text(0.97, 0.03, f"{label} better: {loss}", transform=ax.transAxes, ha="right", color=INK, fontsize=9)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{label} {metric}")
        ax.set_ylabel(f"vcmsa2 {metric}")
        ax.set_title(f"vcmsa2 vs {label}", color=INK, loc="left", fontsize=11)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[1].legend(frameon=False, loc="center right", fontsize=9)
    fig.text(0.01, -0.04, f"Each point is one BAliBASE set; |delta {metric}| <= 0.01 counted as a tie.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    table, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    d = load(table)
    mean_bars(d, os.path.join(outdir, "mean_scores.png"))
    paired(d, os.path.join(outdir, "per_case_sp.png"), "SP")
    paired(d, os.path.join(outdir, "per_case_tc.png"), "TC")
