"""Cache all-layer ESM++ embeddings for benchmark fastas so layer choices can be swept cheaply.

usage: python benchmarks/cache_embeddings.py OUTDIR in1.tfa [in2.tfa ...]
Writes OUTDIR/<name>.npz with one float16 (L, n_hidden_states * hidden) array per sequence.
"""
import os
import sys
import time

import numpy as np

from vcmsa2.embed import embed_sequences, load_model
from vcmsa2.io import read_fasta


def main():
    outdir, fastas = sys.argv[1], sys.argv[2:]
    os.makedirs(outdir, exist_ok=True)
    model, tok = load_model()
    for path in fastas:
        name = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(outdir, name + ".npz")
        if os.path.exists(out):
            continue
        names, seqs = read_fasta(path)
        t = time.time()
        embs = embed_sequences(seqs, model, tok, layers=None, dtype=np.float16)
        np.savez(out, names=np.array(names), seqs=np.array(seqs), *embs)
        print(f"{name}\t{len(seqs)} seqs\t{sum(map(len, seqs))} res\t{time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
