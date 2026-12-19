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
from .consistency import column_consistency, column_detail, format_column_tsv
from .embed import clean_sequence
from .io import format_clustal, format_fasta, read_alignment_fasta, read_fasta

log = logging.getLogger("vcmsa2")


def get_args(argv=None):
    p = argparse.ArgumentParser(prog="vcmsa2", description="Vector-clustering multiple sequence alignment")
    p.add_argument("-i", "--in", dest="fasta", required=True, help="input FASTA of unaligned proteins")
    p.add_argument("-o", "--out", help="output alignment ('-' for stdout)")
    p.add_argument("-f", "--format", choices=["fasta", "clustal"], default="fasta")
    p.add_argument("--scores", help="write per-column embedding consistency scores to this TSV")
    p.add_argument("--html", help="write an HTML view of the alignment coloured by consistency")
    p.add_argument("--html-detail-max", type=int, default=4_000_000, metavar="N",
                   help="--html: embed the per-column pairwise matrices / per-residue column profiles "
                        "only if each has at most N values (default %(default)s; 0 leaves them out)")
    p.add_argument("--aligned", action="store_true",
                   help="input is already aligned (e.g. from MAFFT): only score it (--scores / --html)")

    e = p.add_argument_group("embeddings")
    e.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"HF model id or path (default {DEFAULT_MODEL})")
    e.add_argument("--revision", default=DEFAULT_REVISION, help="model revision to pin ('' for latest)")
    e.add_argument("-l", "--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS),
                   help="hidden-state indices to concatenate (default %(default)s)")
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
    s = a.add_mutually_exclusive_group()
    s.add_argument("--exact", action="store_true",
                   help="compare residues on the full embeddings. Default: fast mode, which first "
                        "reduces wide embeddings with a fixed random sketch (see --sketch-dim)")
    s.add_argument("--sketch-dim", type=int, default=d.sketch_dim, metavar="K",
                   help="fast mode: sketch embeddings wider than K features down to K; -1 picks K "
                        "from the number of residues, 0 is the same as --exact (default %(default)s)")

    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)
    if not (args.out or args.scores or args.html):
        p.error("nothing to write: give at least one of -o, --scores, --html")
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
        from .embed import embed_sequences, load_model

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
                    sketch_dim=0 if args.exact else args.sketch_dim)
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
                f.write(alignment_html(names, rows, residue, column, count, title,
                                       detail=column_detail(rows, embs, center=args.center,
                                                            max_values=args.html_detail_max)))


if __name__ == "__main__":
    main()
