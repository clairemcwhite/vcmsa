"""Per-residue embeddings from ESM++ (ESM-C 600M re-implementation, Synthyra/ESMplusplus_large).

Hidden states of ESM-C grow by ~2 orders of magnitude in norm from the first to the
last block, so layers are layer-normalised individually before being concatenated.
Otherwise the concatenation is dominated by the last few layers.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Synthyra/ESMplusplus_large"
# Pinned: newer revisions of the remote code require transformers >= 4.58.
DEFAULT_REVISION = "36ef85d43b09001f8006774ff35ae1fa62f06a66"
# hidden_states from ESM++ holds one entry per block (36 for large) plus the final
# normed output, i.e. index -1 is the model output and -2 the last block pre-norm.
DEFAULT_LAYERS = tuple(range(-20, -4))
# Layer choice is model-specific: indices tuned on one model do not carry over to
# another. Keys are matched against the end of the model id or path.
# ESM++ small has 31 hidden states (0-30, 960 wide); these four score within a few
# thousandths of its 16-layer stack 11-26 at a quarter of the storage (3,840-D).
MODEL_DEFAULT_LAYERS = {
    "ESMplusplus_large": DEFAULT_LAYERS,
    "ESMplusplus_small": (8, 20, 24, 26),
}


def default_layers(model_name: str = DEFAULT_MODEL) -> tuple[int, ...]:
    """Default hidden-state indices for a model id or local path."""
    name = str(model_name).rstrip("/\\").lower()
    for key, layers in MODEL_DEFAULT_LAYERS.items():
        if name.endswith(key.lower()):
            return layers
    log.warning("no default layers known for %s: using the ESM++ large recipe %s; "
                "pick layers for this model with --layers", model_name, list(DEFAULT_LAYERS))
    return DEFAULT_LAYERS


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_name: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION,
               device: str | None = None):
    from transformers import AutoModelForMaskedLM

    dev = pick_device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        model_name, trust_remote_code=True, revision=revision, dtype=dtype)
    model = model.to(dev).eval()
    return model, model.tokenizer


def clean_sequence(seq: str) -> str:
    return "".join(c for c in str(seq).upper() if c.isalpha())


@torch.no_grad()
def embed_sequences(seqs: Sequence[str], model, tokenizer, layers: Sequence[int] | None = DEFAULT_LAYERS,
                    max_tokens: int = 8000, dtype=np.float32) -> list[np.ndarray]:
    """Return one (len(seq), n_layers * hidden) array per sequence.

    layers=None returns every hidden state (useful for caching and layer sweeps).
    Batches are built from length-sorted sequences so each holds at most ~max_tokens tokens.
    """
    device = next(model.parameters()).device
    order = np.argsort([len(s) for s in seqs])[::-1]
    out: list[np.ndarray | None] = [None] * len(seqs)

    i = 0
    while i < len(order):
        longest = len(seqs[order[i]]) + 2
        n = max(1, max_tokens // longest)
        idx = order[i:i + n]
        i += n
        batch = tokenizer([seqs[j] for j in idx], padding=True, return_tensors="pt").to(device)
        hs = model(**batch, output_hidden_states=True).hidden_states
        sel = hs if layers is None else [hs[l] for l in layers]
        # Normalise each layer separately, then concatenate along the feature axis
        x = torch.cat([F.layer_norm(h.float(), h.shape[-1:]) for h in sel], dim=-1)
        for row, j in enumerate(idx):
            L = len(seqs[j])
            out[j] = x[row, 1:L + 1].cpu().numpy().astype(dtype)  # drop BOS / EOS
        log.debug("embedded %d/%d sequences", min(i, len(order)), len(order))
    return out  # type: ignore[return-value]
