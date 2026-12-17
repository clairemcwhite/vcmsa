"""vcmsa2: multiple sequence alignment by clustering protein language model embeddings."""
from __future__ import annotations

__version__ = "2.0.0"

from .align import Params, align  # noqa: F401


def align_sequences(seqs, model: str | None = None, layers=None, device: str | None = None,
                    params: Params | None = None, revision: str | None = None) -> list[str]:
    """Embed protein sequences and align them: returns one gapped row per sequence, in input order.

    `model` is a Hugging Face id or local path (default ESM++ large, at its pinned revision);
    `layers` defaults to that model's recipe (embed.default_layers). The model is loaded on
    every call: to align many families, call embed.load_model once and use
    embed.embed_sequences and align directly.
    """
    from .embed import DEFAULT_MODEL, DEFAULT_REVISION, clean_sequence, default_layers, embed_sequences, load_model

    seqs = [clean_sequence(s) for s in seqs]
    if model is None:
        model, revision = DEFAULT_MODEL, revision or DEFAULT_REVISION
    net, tok = load_model(model, revision, device)
    embs = embed_sequences(seqs, net, tok, list(layers or default_layers(model)))
    return align(seqs, embs, params or Params())
