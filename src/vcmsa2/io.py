"""FASTA input and alignment output."""
from __future__ import annotations

from typing import Sequence

from .embed import clean_sequence


def read_fasta(path: str) -> tuple[list[str], list[str]]:
    names, seqs = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                names.append(line[1:].split()[0])
                seqs.append([])
            else:
                seqs[-1].append(line)
    return names, [clean_sequence("".join(s)) for s in seqs]


def read_alignment_fasta(path: str) -> tuple[list[str], list[str]]:
    """Read an aligned FASTA, keeping gap characters."""
    names, rows = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                names.append(line[1:].split()[0])
                rows.append([])
            elif line:
                rows[-1].append(line)
    return names, ["".join(r) for r in rows]


def format_fasta(names: Sequence[str], rows: Sequence[str], width: int = 60) -> str:
    out = []
    for name, row in zip(names, rows):
        out.append(f">{name}")
        out.extend(row[i:i + width] for i in range(0, len(row), width))
    return "\n".join(out) + "\n"


def format_clustal(names: Sequence[str], rows: Sequence[str], width: int = 60) -> str:
    pad = max(len(n) for n in names) + 4
    out = ["CLUSTAL W (vcmsa2)", ""]
    for i in range(0, len(rows[0]), width):
        out.extend(f"{n:<{pad}}{r[i:i + width]}" for n, r in zip(names, rows))
        out.append("")
    return "\n".join(out) + "\n"
