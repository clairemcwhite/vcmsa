"""vcmsa2 command line interface."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import numpy as np

from . import __version__
from .align import Params, align
from .embed import DEFAULT_LAYERS, DEFAULT_MODEL, DEFAULT_REVISION
from .consistency import column_consistency, format_column_tsv
from .embed import clean_sequence
from .io import format_clustal, format_fasta, read_alignment_fasta, read_fasta

log = logging.getLogger("vcmsa2")


def get_args(argv=None):
    p = argparse.ArgumentParser(
        prog="vcmsa2", description="Vector-clustering multiple sequence alignment",
        epilog="examples:  vcmsa2 in.fasta > out.aln   |   vcmsa2 -i in.fasta -o out.aln --html out.html")
    p.add_argument("input", nargs="?", metavar="FASTA", help="input FASTA of unaligned proteins")
    p.add_argument("-i", "--in", dest="fasta", help="input FASTA (same as the positional argument)")
    p.add_argument("-o", "--out", help="output alignment (default: stdout, unless --scores or --html is given)")
    p.add_argument("-f", "--format", choices=["fasta", "clustal"], default="fasta")
    p.add_argument("--scores", help="write per-column embedding consistency scores to this TSV")
    p.add_argument("--html", help="write an HTML view of the alignment coloured by consistency")
    p.add_argument("--aligned", action="store_true",
                   help="input is already aligned (e.g. from MAFFT): only score it (--scores / --html)")

    e = p.add_argument_group("embeddings")
    e.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"HF model id or path (default {DEFAULT_MODEL})")
    e.add_argument("--revision", default=None,
                   help="model revision (default: a pinned revision for the default model, the latest "
                        "for any other; '' for latest)")
    e.add_argument("-l", "--layers", type=int, nargs="+", default=None,
                   help="hidden-state indices to concatenate (default: per model; "
                        f"{' '.join(map(str, DEFAULT_LAYERS))} for ESM++ large, 8 20 24 26 for ESM++ small)")
    e.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    e.add_argument("--max-tokens", type=int, default=8000, help="tokens per embedding batch")
    e.add_argument("--emb-in", help="load embeddings from a .npz written by --emb-out instead of running the model")
    e.add_argument("--emb-out", help="save embeddings to this .npz")

    d = Params()
    a = p.add_argument_group("alignment")
    a.add_argument("--no-center", dest="center", action="store_false", help="don't mean-centre embeddings")
    a.add_argument("--min-anchor-frac", type=float, default=d.min_anchor_frac)
    a.add_argument("--match-threshold", type=float, default=d.match_threshold)
    a.add_argument("--merge-threshold", type=float, default=d.merge_threshold)
    a.add_argument("--refine", choices=["full", "free", "none"], default=d.refine,
                   help="leave-one-out refinement: re-place whole sequences (full), only non-anchor "
                        "residues (free), or skip (default %(default)s)")
    a.add_argument("--refine-rounds", type=int, default=d.refine_rounds)
    a.add_argument("--smooth", type=int, default=d.smooth,
                   help="diagonal smoothing half-width when picking best hits (default %(default)s)")
    a.add_argument("--no-zscore", dest="zscore", action="store_false",
                   help="don't z-score pairwise similarities when picking best hits")
    a.add_argument("--sketch-dim", type=int, default=d.sketch_dim,
                   help="count-sketch embeddings wider than this to this many features before aligning; "
                        "-1 picks the width from the input size, 0 aligns on the full embeddings "
                        "(default %(default)s)")
    a.add_argument("--exact", dest="sketch_dim", action="store_const", const=0,
                   help="align on the full embeddings (same as --sketch-dim 0): slower, no approximation")

    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)
    if args.input and args.fasta:
        p.error("give the input FASTA once: either as an argument or with -i")
    if args.revision is None:
        args.revision = DEFAULT_REVISION if args.model == DEFAULT_MODEL else ""
    args.fasta = args.fasta or args.input
    if not args.fasta:
        p.error("no input: give a FASTA file")
    if not (args.out or args.scores or args.html):
        if args.aligned:
            p.error("nothing to write: with --aligned give at least one of --scores, --html")
        args.out = "-"
    return args


def load_embeddings(path, names, seqs):
    z = np.load(path)
    if list(z["seqs"]) != list(seqs):
        sys.exit(f"{path} does not match the sequences in the input FASTA")
    return [z[f"arr_{i}"].astype(np.float32) for i in range(len(seqs))]


def main(argv=None):
    args = get_args(argv)
    logging.basicConfig(level=[logging.WARNING, logging.INFO, logging.DEBUG][min(args.verbose, 2)],
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if not os.path.isfile(args.fasta):
        sys.exit(f"input FASTA not found: {args.fasta}")
    if args.aligned:
        names, rows = read_alignment_fasta(args.fasta)
        rows = ["".join(ch if ch.isalpha() else "-" for ch in r.upper()) for r in rows]
        seqs = [clean_sequence(r) for r in rows]
    else:
        names, seqs = read_fasta(args.fasta)
    if not seqs:
        sys.exit(f"no sequences in {args.fasta}")
    if len(set(names)) != len(names):
        sys.exit("sequence names must be unique")

    t = time.time()
    if args.emb_in:
        embs = load_embeddings(args.emb_in, names, seqs)
    else:
        from .embed import default_layers, embed_sequences, load_model

        if args.layers is None:
            args.layers = list(default_layers(args.model))

        model, tok = load_model(args.model, args.revision or None, args.device)
        embs = embed_sequences(seqs, model, tok, args.layers, args.max_tokens)
        if args.emb_out:
            np.savez(args.emb_out, names=np.array(names), seqs=np.array(seqs), *embs)
    log.info("embeddings ready in %.1fs", time.time() - t)

    if not args.aligned:
        rows = run_alignment(args, seqs, embs)
    write_outputs(args, names, rows, embs)


def run_alignment(args, seqs, embs):
    t = time.time()
    params = Params(center=args.center, min_anchor_frac=args.min_anchor_frac,
                    match_threshold=args.match_threshold, merge_threshold=args.merge_threshold,
                    refine_rounds=args.refine_rounds, refine=args.refine, smooth=args.smooth, zscore=args.zscore,
                    sketch_dim=args.sketch_dim)
    rows = align(seqs, embs, params)
    log.info("aligned %d sequences into %d columns in %.1fs", len(seqs), len(rows[0]), time.time() - t)
    return rows


def write_outputs(args, names, rows, embs):
    if args.out:
        text = (format_fasta if args.format == "fasta" else format_clustal)(names, rows)
        if args.out == "-":
            sys.stdout.write(text)
        else:
            with open(args.out, "w") as f:
                f.write(text)
    if args.scores or args.html:
        residue, column, count = column_consistency(rows, embs, center=args.center)
        if args.scores:
            with open(args.scores, "w") as f:
                f.write(format_column_tsv(column, count, residue, len(rows)))
        if args.html:
            from .view import alignment_html

            title = os.path.basename(args.out if args.out and args.out != "-" else args.fasta)
            with open(args.html, "w") as f:
                f.write(alignment_html(names, rows, residue, column, count, title))


if __name__ == "__main__":
    main()
