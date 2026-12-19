"""Entry points that reach vcmsa2.align(): the command line (vcmsa2.cli, python -m vcmsa2),
FASTA/alignment I/O, consistency scores, the HTML view, and the embedding step.

The language model is never loaded: the CLI's model path runs against monkeypatched
load_model/embed_sequences, and embed_sequences itself against a tiny fake torch model
and tokenizer. Expected values are worked by hand. No test here only records the current output.
"""
import json
import runpy
import sys
import types

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

import vcmsa2
from vcmsa2 import cli, embed
from vcmsa2.align import Params
from vcmsa2.consistency import column_consistency, format_column_tsv, residue_index
from vcmsa2.io import format_clustal, format_fasta, read_alignment_fasta, read_fasta
from vcmsa2.view import BINS, alignment_html

ONE_HOT = np.eye(8, dtype=np.float32)
NAMES = ["s0", "s1"]
SEQS = ["ACDE", "ACE"]
EMBS = [ONE_HOT[[0, 1, 2, 3]], ONE_HOT[[0, 1, 3]]]
ALIGNED = ["ACDE", "AC-E"]          # the only sensible alignment of these embeddings


@pytest.fixture
def inputs(tmp_path):
    fa = tmp_path / "in.fa"
    fa.write_text("".join(f">{n} some description\n{s}\n" for n, s in zip(NAMES, SEQS)))
    npz = tmp_path / "emb.npz"
    np.savez(npz, names=np.array(NAMES), seqs=np.array(SEQS), *EMBS)
    return fa, npz


# ------------------------------------------------------------------ io

def test_read_fasta_cleans_and_joins(tmp_path):
    p = tmp_path / "a.fa"
    p.write_text(">s1 desc here\nac-d\n\nEF*\n>s2\n  XY 1 \n")
    assert read_fasta(str(p)) == (["s1", "s2"], ["ACDEF", "XY"])


def test_read_alignment_fasta_keeps_gaps(tmp_path):
    p = tmp_path / "a.fa"
    p.write_text(">x d\nAC-\n.D\n\n>y\nAC-ED\n")
    assert read_alignment_fasta(str(p)) == (["x", "y"], ["AC-.D", "AC-ED"])


def test_format_fasta_wraps_lines():
    assert format_fasta(["a", "b"], ["ABCDEFG", "-------"], width=3) == \
        ">a\nABC\nDEF\nG\n>b\n---\n---\n-\n"
    assert format_fasta(["a"], ["A" * 60]) == ">a\n" + "A" * 60 + "\n"


def test_format_clustal_hand_worked():
    assert format_clustal(["a", "bb"], ["AC-D", "ACED"], width=2) == \
        "CLUSTAL W (vcmsa2)\n\na     AC\nbb    AC\n\na     -D\nbb    ED\n\n"


def test_clean_sequence():
    assert embed.clean_sequence("ac-d*e 1\n") == "ACDE"
    assert embed.clean_sequence("") == ""


# ------------------------------------------------------------------ consistency

def test_residue_index_hand_worked():
    idx = residue_index(["A-C", ".BD"], np.array([0, 2, 4]))
    assert idx.tolist() == [[0, -1, 1], [-1, 2, 3]]


def test_column_consistency_hand_worked():
    # one column of three residues a=(1,0), b=(0,1), c=(1,0): pairwise cosines ab=0, ac=1, bc=0
    rows = ["AB", "A-", "AC"]
    embs = [np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])]
    residue, column, count = column_consistency(rows, embs, center=False)
    assert count.tolist() == [3, 2]
    assert_allclose(residue[:, 0], [0.5, 0.0, 0.5], atol=1e-6)
    assert_allclose(column, [1 / 3, 1.0], atol=1e-6)
    assert_allclose(residue[[0, 2], 1], [1.0, 1.0], atol=1e-6)
    assert np.isnan(residue[1, 1])


def test_column_consistency_single_residue_column_is_nan():
    residue, column, count = column_consistency(["A-", "-C"], [np.ones((1, 2)), np.ones((1, 2))], center=False)
    assert count.tolist() == [1, 1]
    assert np.isnan(column).all() and np.isnan(residue).all()


def test_column_consistency_rejects_ragged_rows():
    with pytest.raises(ValueError):
        column_consistency(["AC", "A"], [np.ones((2, 2)), np.ones((1, 2))])


def test_format_column_tsv_hand_worked():
    text = format_column_tsv(np.array([1.0, np.nan]), np.array([2, 1]),
                             np.array([[1.0, np.nan], [0.5, np.nan]]), n_seqs=2)
    assert text == ("column\tn_residues\toccupancy\tmean_cosine\tmin_residue_cosine\n"
                    "1\t2\t1.000\t1.0000\t0.5000\n"
                    "2\t1\t0.500\tNA\tNA\n")


# ------------------------------------------------------------------ view

def _data(page):
    start = page.index("const D = ") + len("const D = ")
    return json.loads(page[start:page.index(";\n", start)])


def test_alignment_html_embeds_data_and_escapes():
    residue = np.array([[1.0, np.nan], [1.0, 0.12345]])
    page = alignment_html(["a</script>", "b"], ["A-", "AC"], residue, np.array([1.0, np.nan]),
                          np.array([2, 1]), title="<t>")
    d = _data(page)
    assert d == {"names": ["a</script>", "b"], "rows": ["A-", "AC"],
                 "residue": [[1.0, None], [1.0, 0.123]], "column": [1.0, None],
                 "count": [2, 1], "bins": BINS}
    assert "a</script>" not in page
    assert "<title>&lt;t&gt;</title>" in page and "<t>" not in page


# ------------------------------------------------------------------ embed (no model)

class FakeTokenizer:
    """BOS=1, residue c -> ord(c) - 60, EOS=2, pad=0."""

    def __call__(self, seqs, padding=True, return_tensors="pt"):
        T = max(len(s) for s in seqs) + 2
        ids = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, :len(s) + 2] = torch.tensor([1] + [ord(c) - 60 for c in s] + [2])
        batch = types.SimpleNamespace(data={"input_ids": ids})
        batch.to = lambda device: batch.data
        return batch


def fake_hidden(token_id, layer, H):
    return np.sin(token_id * (np.arange(H) + 1) * (layer + 1) * 0.1)


class FakeModel(torch.nn.Module):
    """hidden_states[l][b, t] = fake_hidden(token, l): depends only on the token at t."""

    def __init__(self, n_layers=4, H=6):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.n_layers, self.H, self.batch_sizes = n_layers, H, []

    def forward(self, input_ids, output_hidden_states=False):
        self.batch_sizes.append(input_ids.shape[0])
        hs = tuple(torch.tensor(np.array([[fake_hidden(int(t), l, self.H) for t in row] for row in input_ids]),
                                dtype=torch.float32) for l in range(self.n_layers))
        return types.SimpleNamespace(hidden_states=hs)


def layer_norm(x, eps=1e-5):
    return (x - x.mean()) / np.sqrt(x.var() + eps)


def expected_embedding(seq, layers, H=6):
    return np.array([np.concatenate([layer_norm(fake_hidden(ord(c) - 60, l, H)) for l in layers])
                     for c in seq])


def test_embed_sequences_selects_layers_normalises_and_restores_order():
    model = FakeModel()
    seqs = ["ACD", "EFGHI", "KL"]
    out = embed.embed_sequences(seqs, model, FakeTokenizer(), layers=[-2, -1], max_tokens=10)
    # length-sorted batches of at most ~10 tokens: [EFGHI] (7 tokens), then [ACD, KL]
    assert model.batch_sizes == [1, 2]
    for s, e in zip(seqs, out):
        assert e.dtype == np.float32 and e.shape == (len(s), 12)
        assert_allclose(e, expected_embedding(s, [2, 3]), rtol=1e-4, atol=1e-4)


def test_embed_sequences_all_layers():
    out = embed.embed_sequences(["AC"], FakeModel(n_layers=3), FakeTokenizer(), layers=None)
    assert_allclose(out[0], expected_embedding("AC", [0, 1, 2]), rtol=1e-4, atol=1e-4)


def test_pick_device(monkeypatch):
    assert embed.pick_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert embed.pick_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None:
        monkeypatch.setattr(mps, "is_available", lambda: False)
    assert embed.pick_device().type == "cpu"
    if mps is not None:
        monkeypatch.setattr(mps, "is_available", lambda: True)
        assert embed.pick_device().type == "mps"


@pytest.mark.parametrize("device, dtype", [("cpu", torch.float32), ("cuda", torch.bfloat16)])
def test_load_model_without_downloading(monkeypatch, device, dtype):
    calls = []

    class Loaded:
        tokenizer = "the tokenizer"

        def to(self, dev):
            self.dev = dev
            return self

        def eval(self):
            return self

    class Auto:
        @staticmethod
        def from_pretrained(name, **kw):
            calls.append((name, kw))
            return Loaded()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModelForMaskedLM=Auto))
    model, tok = embed.load_model("some/model", "rev1", device)
    assert tok == "the tokenizer" and model.dev.type == device
    assert calls == [("some/model", {"trust_remote_code": True, "revision": "rev1", "dtype": dtype})]


# ------------------------------------------------------------------ cli: arguments

def test_get_args_defaults_match_params(inputs):
    fa, _ = inputs
    a = cli.get_args(["-i", str(fa), "-o", "x"])
    d = Params()
    assert (a.center, a.min_anchor_frac, a.match_threshold, a.merge_threshold, a.refine, a.refine_rounds,
            a.smooth, a.zscore) == (d.center, d.min_anchor_frac, d.match_threshold, d.merge_threshold,
                                    d.refine, d.refine_rounds, d.smooth, d.zscore)
    assert (a.exact, a.sketch_dim) == (False, d.sketch_dim)
    assert a.format == "fasta" and a.layers == list(embed.DEFAULT_LAYERS) and a.max_tokens == 8000
    assert a.model == embed.DEFAULT_MODEL and a.revision == embed.DEFAULT_REVISION


@pytest.mark.parametrize("argv", [
    [],                                        # -i is required
    ["-i", "x.fa"],                            # nothing to write
    ["-i", "x.fa", "-o", "y", "--refine", "bogus"],
    ["-i", "x.fa", "-o", "y", "-f", "phylip"],
    ["-i", "x.fa", "-o", "y", "--smooth", "one"],
    ["-i", "x.fa", "-o", "y", "--exact", "--sketch-dim", "512"],
])
def test_get_args_errors_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.get_args(argv)
    assert e.value.code == 2


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        cli.get_args(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"vcmsa2 {vcmsa2.__version__}"


def test_options_reach_params(monkeypatch, inputs):
    fa, npz = inputs
    seen = []

    def fake_align(seqs, embs, params):
        seen.append(params)
        return list(seqs)

    monkeypatch.setattr(cli, "align", fake_align)
    args = cli.get_args(["-i", str(fa), "-o", "-", "--no-center", "--min-anchor-frac", "0.3",
                         "--match-threshold", "0.1", "--merge-threshold", "0.4", "--refine", "free",
                         "--refine-rounds", "3", "--smooth", "2", "--no-zscore"])
    assert cli.run_alignment(args, ["AC", "DE"], [np.ones((2, 2))] * 2) == ["AC", "DE"]
    assert seen == [Params(center=False, min_anchor_frac=0.3, match_threshold=0.1, merge_threshold=0.4,
                           refine="free", refine_rounds=3, smooth=2, zscore=False)]


@pytest.mark.parametrize("flags,sketch_dim", [([], Params().sketch_dim), (["--exact"], 0),
                                              (["--sketch-dim", "512"], 512), (["--sketch-dim", "0"], 0)])
def test_exact_and_sketch_flags_reach_params(monkeypatch, inputs, flags, sketch_dim):
    fa, _ = inputs
    seen = []
    monkeypatch.setattr(cli, "align", lambda seqs, embs, params: seen.append(params) or list(seqs))
    cli.run_alignment(cli.get_args(["-i", str(fa), "-o", "-"] + flags), ["AC", "DE"], [np.ones((2, 2))] * 2)
    assert seen == [Params(sketch_dim=sketch_dim)]


# ------------------------------------------------------------------ cli: main

def test_main_fasta_to_stdout(inputs, capsys):
    fa, npz = inputs
    cli.main(["-i", str(fa), "--emb-in", str(npz), "-o", "-"])
    assert capsys.readouterr().out == ">s0\nACDE\n>s1\nAC-E\n"


def test_main_clustal_to_file(inputs, tmp_path):
    fa, npz = inputs
    out = tmp_path / "out.aln"
    cli.main(["-i", str(fa), "--emb-in", str(npz), "-o", str(out), "-f", "clustal"])
    assert out.read_text() == "CLUSTAL W (vcmsa2)\n\ns0    ACDE\ns1    AC-E\n\n"


def test_main_scores_and_html(inputs, tmp_path):
    fa, npz = inputs
    cli.main(["-i", str(fa), "--emb-in", str(npz), "--no-center", "-o", str(tmp_path / "res.fa"),
              "--scores", str(tmp_path / "s.tsv"), "--html", str(tmp_path / "v.html")])
    assert (tmp_path / "s.tsv").read_text() == (
        "column\tn_residues\toccupancy\tmean_cosine\tmin_residue_cosine\n"
        "1\t2\t1.000\t1.0000\t1.0000\n"
        "2\t2\t1.000\t1.0000\t1.0000\n"
        "3\t1\t0.500\tNA\tNA\n"
        "4\t2\t1.000\t1.0000\t1.0000\n")
    page = (tmp_path / "v.html").read_text()
    assert "<title>res.fa</title>" in page
    assert _data(page)["rows"] == ALIGNED


def test_main_html_title_falls_back_to_input_name(inputs, tmp_path):
    fa, npz = inputs
    cli.main(["-i", str(fa), "--emb-in", str(npz), "--html", str(tmp_path / "v.html")])
    assert "<title>in.fa</title>" in (tmp_path / "v.html").read_text()


def test_main_aligned_input_is_rescored_not_realigned(tmp_path, monkeypatch):
    fa = tmp_path / "aln.fa"
    fa.write_text(">a\nac.e\n>b\nACDE\n")
    npz = tmp_path / "e.npz"
    np.savez(npz, names=np.array(["a", "b"]), seqs=np.array(["ACE", "ACDE"]),
             *[ONE_HOT[[0, 1, 3]], ONE_HOT[[0, 1, 2, 3]]])
    monkeypatch.setattr(cli, "align", lambda *a: pytest.fail("align must not run with --aligned"))
    cli.main(["-i", str(fa), "--aligned", "--emb-in", str(npz), "--no-center",
              "-o", str(tmp_path / "o.fa"), "--scores", str(tmp_path / "s.tsv")])
    assert (tmp_path / "o.fa").read_text() == ">a\nAC-E\n>b\nACDE\n"
    assert (tmp_path / "s.tsv").read_text().splitlines()[3] == "3\t1\t0.500\tNA\tNA"


def test_main_model_path_and_emb_out_roundtrip(inputs, tmp_path, monkeypatch, capsys):
    fa, _ = inputs
    calls = {}

    def fake_load(model, revision, device):
        calls["load"] = (model, revision, device)
        return "MODEL", "TOK"

    def fake_embed(seqs, model, tok, layers, max_tokens):
        calls["embed"] = (list(seqs), model, tok, layers, max_tokens)
        return [EMBS[SEQS.index(s)] for s in seqs]

    monkeypatch.setattr(embed, "load_model", fake_load)
    monkeypatch.setattr(embed, "embed_sequences", fake_embed)
    out_npz = tmp_path / "saved.npz"
    cli.main(["-i", str(fa), "-o", "-", "-m", "my/model", "--revision", "", "--device", "cpu",
              "-l", "3", "4", "--max-tokens", "123", "--emb-out", str(out_npz)])
    assert capsys.readouterr().out == ">s0\nACDE\n>s1\nAC-E\n"
    assert calls == {"load": ("my/model", None, "cpu"), "embed": (SEQS, "MODEL", "TOK", [3, 4], 123)}
    # the saved embeddings load back through --emb-in and give the same alignment
    monkeypatch.setattr(embed, "load_model", lambda *a: pytest.fail("model must not load with --emb-in"))
    cli.main(["-i", str(fa), "--emb-in", str(out_npz), "-o", "-"])
    assert capsys.readouterr().out == ">s0\nACDE\n>s1\nAC-E\n"


def test_load_embeddings_checks_sequences(tmp_path):
    npz = tmp_path / "e.npz"
    np.savez(npz, names=np.array(NAMES), seqs=np.array(SEQS), *[e.astype(np.float64) for e in EMBS])
    got = cli.load_embeddings(str(npz), NAMES, SEQS)
    assert all(g.dtype == np.float32 for g in got)
    assert_allclose(got[1], EMBS[1])
    with pytest.raises(SystemExit) as e:
        cli.load_embeddings(str(npz), NAMES, ["ACDE", "ACD"])
    assert "does not match" in str(e.value.code)


def test_main_rejects_duplicate_names(tmp_path):
    fa = tmp_path / "d.fa"
    fa.write_text(">x\nAC\n>x\nAD\n")
    with pytest.raises(SystemExit) as e:
        cli.main(["-i", str(fa), "-o", "-", "--emb-in", "unused.npz"])
    assert "unique" in str(e.value.code)


def test_main_rejects_empty_input(tmp_path):
    fa = tmp_path / "e.fa"
    fa.write_text("\n")
    with pytest.raises(SystemExit) as e:
        cli.main(["-i", str(fa), "-o", "-", "--emb-in", "unused.npz"])
    assert "no sequences" in str(e.value.code)


def test_python_dash_m_runs_the_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["vcmsa2", "--version"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("vcmsa2", run_name="__main__")
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"vcmsa2 {vcmsa2.__version__}"


# ------------------------------------------------------------------ column inspector detail

def _detail_inputs():
    rng = np.random.default_rng(0)
    rows = ["AC-D", "ACED", "-CE-"]
    embs = [rng.normal(size=(sum(ch != "-" for ch in r), 8)).astype(np.float32) for r in rows]
    return rows, embs


def test_column_detail_matches_consistency_and_brute_force():
    from vcmsa2.align import prepare
    from vcmsa2.consistency import column_detail

    rows, embs = _detail_inputs()
    residue, column, count = column_consistency(rows, embs)
    d = column_detail(rows, embs)
    X, offsets = prepare(embs, True)
    idx = residue_index(rows, offsets)
    deq = lambda q: q / 127.5 - 1

    # profile: mean cosine of every residue to every column, leaving itself out of its own
    prof = deq(d["profile"].astype(float))
    assert prof.shape == (len(X), 4)
    for s in range(3):
        for c in range(4):
            if idx[s, c] < 0:
                assert d["alt_col"][s, c] == -1 and np.isnan(d["alt_score"][s, c])
                continue
            want = np.array([np.mean([X[idx[s, c]] @ X[j] for j in idx[:, k] if j >= 0 and j != idx[s, c]])
                             for k in range(4)])
            np.testing.assert_allclose(prof[idx[s, c]], want, atol=0.005)
            np.testing.assert_allclose(prof[idx[s, c], c], residue[s, c], atol=0.005)
            other = np.where(np.arange(4) == c, -np.inf, want)
            assert d["alt_col"][s, c] == other.argmax()
            np.testing.assert_allclose(d["alt_score"][s, c], other.max(), atol=1e-5)

    # pair: the k x k cosine matrix of each column with >= 2 residues, in column order
    o = 0
    for c in range(4):
        m = idx[idx[:, c] >= 0, c]
        np.testing.assert_allclose(deq(d["pair"][o:o + len(m) ** 2].astype(float)).reshape(len(m), len(m)),
                                   X[m] @ X[m].T, atol=0.005)
        o += len(m) ** 2
    assert o == len(d["pair"])


def test_column_detail_budget_drops_bulk_arrays_only():
    from vcmsa2.consistency import column_detail

    rows, embs = _detail_inputs()
    d = column_detail(rows, embs, max_values=0)
    assert d["pair"] is None and d["profile"] is None
    assert (d["alt_col"] >= 0).sum() == sum(len(e) for e in embs)


def test_alignment_html_embeds_detail():
    import base64
    from vcmsa2.consistency import column_detail

    rows, embs = _detail_inputs()
    residue, column, count = column_consistency(rows, embs)
    detail = column_detail(rows, embs)
    d = _data(alignment_html(["a", "b", "c"], rows, residue, column, count, detail=detail))
    assert base64.b64decode(d["pair"]) == detail["pair"].tobytes()
    assert base64.b64decode(d["profile"]) == detail["profile"].tobytes()
    assert d["alt"]["col"][0] == [int(c) if c >= 0 else None for c in detail["alt_col"][0]]
    assert d["alt"]["score"][2][0] is None
