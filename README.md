vcmsa
=========
Python library to run vector clustering Multiple Sequence Alignment (vcMSA). 

### About

VcMSA uses protein language models to allow alignment of protein sets with conserved function/structure but poorly conserved sequence.

Version 2 (`vcmsa2`) is the current aligner. The original pipeline from the 2023 paper is still
shipped as the `vcmsa` command and is described under [vcmsa v1](#vcmsa-v1-legacy) below.

## vcmsa2

### Quick start

```bash
pip install git+https://github.com/clairemcwhite/vcmsa.git
vcmsa2 proteins.fasta > proteins.aln
```

That is all that is needed: the protein language model
([ESM++ large](https://huggingface.co/Synthyra/ESMplusplus_large), ESM-C 600M, a 2.3 GB download) is
fetched from Hugging Face on the first run and cached. A GPU is used if there is one; otherwise the
model runs on CPU, where embedding is the slow step (about a minute for 20 short sequences on one
core, model loading included) and the alignment itself takes seconds.

More options:

```bash
vcmsa2 -i in.fasta -o out.aln                                  # same, with flags
vcmsa2 -i in.fasta -o out.aln -f clustal --emb-out in.emb.npz  # Clustal output, cache embeddings
vcmsa2 -i in.fasta -o out.aln --emb-in in.emb.npz              # re-align without the model
vcmsa2 -i in.fasta -o out.aln -m Synthyra/ESMplusplus_small    # smaller, faster model
vcmsa2 -i in.fasta -o out.aln --exact                          # no sketch (see Speed)
vcmsa2 -h                                                      # everything else
```

From Python:

```python
import vcmsa2
rows = vcmsa2.align_sequences(["MKTAYIAKQRQISFVKSHFSRQ", "MKTAYIAKQRISFVKSHFSRQLE", "MKAYIAKQRQISFVKHFSRQ"])
# one gapped string per sequence, in input order
```

To align many families in one process, load the model once (`vcmsa2.embed.load_model`,
`vcmsa2.embed.embed_sequences`) and call `vcmsa2.align(seqs, embeddings)` per family.

Column consistency scores and a coloured alignment view:

```bash
vcmsa2 -i in.fasta -o out.aln --scores out.scores.tsv --html out.html
# score / view any existing alignment (e.g. MAFFT) with the same embeddings
vcmsa2 -i mafft.fasta --aligned --emb-in in.emb.npz --scores mafft.scores.tsv --html mafft.html
```

- `--scores` writes one row per column: number of residues, occupancy, the mean pairwise
  cosine similarity of the column's residue embeddings, and its lowest per-residue score.
- `--html` writes a standalone page, viewable offline. Each residue is shaded by its mean
  cosine to the other residues in its column, or by its column's score, and a bar track shows
  each column's score. Hovering shows the values. The **relative** scale bins by the
  alignment's own quantiles, to find weak columns. The **absolute** scale uses fixed cosine
  bins, to compare alignments.

How it works:

1. **Embeddings.** Outputs of blocks 18-33 of the 36 ESM++ blocks (`--layers`, default `-20 ... -5`)
   are layer-normalised individually and then concatenated. Raw hidden-state norms grow
   ~80x with depth, so without per-layer normalisation the deepest layers dominate.
   Features are then mean-centred over the input set and L2-normalised.
   Layer choice is model-specific. With `-m Synthyra/ESMplusplus_small` the default is hidden
   states `8 20 24 26` (3,840-D per residue); for any other model, pick layers with `--layers`.
2. **Anchors.** Reciprocal best hits between every pair of sequences, picked on row/column
   z-scored cosine similarity. Each pair keeps only its heaviest co-linear (non-crossing) chain.
3. **Columns.** The RBH graph is split into columns with at most one residue per sequence:
   connected components, plus walktrap when a sequence appears twice. Only columns covering
   more than half the sequences are kept.
4. **Ordering.** Columns are accepted strongest-first if the column order stays acyclic. This
   replaces the feedback-edge and cycle-removal heuristics in v1.
5. **Completion.** Each unplaced run of residues is aligned by DP to the column centroids
   between its flanking columns. Residues with no positive match become new columns that later
   sequences can join. This replaces v1's iterative gap-filling loop. Sequences are placed
   best-anchored first, so the result does not depend on input order.
6. **Refinement.** Each sequence in turn is removed and re-placed against the other sequences'
   columns, until nothing changes (`--refine full`). Because anchors are re-placed too, this
   repairs misordered anchor columns.
7. **Merge.** Adjacent columns with disjoint sequences and similar centroids are merged.

### Speed

By default, embeddings wider than 1,152 features are reduced with a fixed signed count sketch
before aligning (1,152 features up to 2,000 residues in total, narrower for larger inputs, never
below 384). Similarities are then approximate, and alignments can differ slightly from the exact
ones. `--exact` (or `--sketch-dim 0`) aligns on the full embeddings.

On 90 families the method was not tuned on (40 QuanTest2 sets of 20 sequences, 50 HOMSTRAD
families; ESM++ large, 1 CPU core, alignment time without embedding):

| | mean SP | mean TC | align time, all 90 |
|---|---|---|---|
| `--exact` | 0.8739 | 0.8314 | 95.8 s |
| default (sketch) | 0.8756 | 0.8341 | 8.0 s |

Single families move in both directions (SP lower on 31, equal on 31, higher on 28); the largest
drops were 0.019 SP and 0.045 TC.

The first run compiles the alignment kernels (a few seconds); later runs reuse the compiled cache.

Not yet ported from v1: outlier sequence exclusion, sequence sub-grouping with mafft merging,
attention-head selection, and PCA plots.

### Benchmark

BAliBASE 3, all BBS sets with at most 2,700 residues in total (32 from RV11, 28 from RV12). Scores are
SP and TC on reference core blocks (`benchmarks/score.py`). Both vcmsa versions were given identical
ESM++ features (same layers, per-layer normalisation). These numbers were measured on the full
embeddings (what `--exact` gives now), before the sketch became the default, and have not been re-run
with it.

| | RV11 SP | RV11 TC | RV12 SP | RV12 TC |
|---|---|---|---|---|
| MAFFT L-INS-i 7.471 | 0.692 | 0.504 | **0.939** | 0.866 |
| vcmsa v1 algorithm + ESM++ | 0.762 | 0.593 | 0.915 | 0.836 |
| **vcmsa2** + ESM++ | **0.793** | **0.620** | 0.935 | **0.867** |

![Mean scores](benchmarks/figures/mean_scores.png)
![Per-case SP](benchmarks/figures/per_case_sp.png)

Per-case wins/losses (|ΔSP| > 0.01) for vcmsa2: RV11 14/6 vs v1 and 26/4 vs MAFFT; RV12 3/2 vs v1 and 12/4 vs MAFFT.
Most of the RV12 gain over v1 comes from one set (BBS12020, SP 0.50 -> 1.00), where refinement repaired a misordered anchor.
vcmsa2 parameters (layers, thresholds, z-scoring) were tuned on RV11, so RV12 is the less biased comparison.
Alignment times for the current code are under [Speed](#speed).

Reproduce (BAliBASE 3 from https://www.lbgi.fr/balibase/):
```bash
PYTHONPATH=src python benchmarks/cache_embeddings.py emb/ BAliBASE/RV1[12]/BBS*.tfa   # all-layer cache
for f in BAliBASE/RV1[12]/BBS*.tfa; do linsi --quiet $f > mafft_out/$(basename $f .tfa).fasta; done
PYTHONPATH=src:benchmarks python benchmarks/run_bench.py emb/ BAliBASE/ --out v2_out/
PYTHONPATH=src:benchmarks python benchmarks/compare.py BAliBASE/ mafft=mafft_out/ v2=v2_out/ > results.tsv
python benchmarks/plot_results.py results.tsv figures/   # expects mafft, old and v2 columns
```

Notes: the ESM++ model code is pinned to one revision (`--revision`), which has been run with
transformers 4.57 and 5.24. All numbers above are fp32 on CPU.
On CUDA, embeddings are computed in bf16; this has not been benchmarked yet.


[Project Github repo](https://github.com/clairemcwhite/vcmsa)

[Colab notebook](https://colab.research.google.com/drive/1h8WcsMzi8pYr-O3jW03knt7ePcv22o-F?authuser=1#scrollTo=oVkGfduwiAkw)

## vcmsa v1 (legacy)

The pipeline published in the 2023 paper. It needs extra dependencies (`pip install "vcmsa[legacy]"`
or the conda environment below) and a ProtT5 or ProtBert model.

#### Authors
Claire D. McWhite

Isabel Armour-Garb

Mona Singh

### Citation

CD McWhite, I Armour-Garb, M Singh, "Leveraging protein language models for accurate multiple sequence alignments", Genome Research, 2023

### Inputs

 - Fasta file of protein sequences to be aligned
 - huggingface protein language model
     - Either path to downloaded model, or name of the model e.g. "prot_t5_xl_uniref50"
     - Tested on https://huggingface.co/Rostlab/prot_t5_xl_uniref50 and https://huggingface.co/Rostlab/prot_bert_bfd

### Downloading a language model from Huggingface

- Example for the prot_t5_xl_uniref50 model.
- vcMSA was also tested with prot_bert_bfd model, however output alignments differ from the t5 model

```bash

from transformers import T5Tokenizer, T5Model
tokenizer = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_uniref50")
tokenizer.save_pretrained('prot_t5_xl_uniref50')
model = T5Model.from_pretrained("Rostlab/prot_t5_xl_uniref50")
model.save_pretrained('prot_t5_xl_uniref50')
```



### Installation
vcmsa can be directly installed with [sudo permission] from pypi

```bash
conda create --prefix vcmsa_env --file vcmsa/environment.txt
conda activate vcmsa_env
pip install vcmsa 
```

or 

```bash
conda create --prefix vcmsa_env --file vcmsa/environment.txt 

conda activate vcmsa_env
easy_install install vcmsa
```
Alternatively, vcmsa can also be installed from source. 

```bash
git clone --branch main --quiet https://github.com/clairemcwhite/vcmsa.git

conda create --prefix vcmsa_env --file vcmsa/environment.txt

conda activate vcmsa_env
cd vcmsa
pip install ".[legacy]"     # installs both vcmsa (v1, bin/vcmsa) and vcmsa2
```

As this code is in development, please submit cases where vcmsa fails as a github Issue : [https://github.com/clairemcwhite/vcmsa/issues](https://github.com/clairemcwhite/vcmsa/issues)


### Package usage

```python


### Command line usage

$ vcmsa  


usage: vcmsa [-h] -i FASTA_PATH [-e EMBEDDING_PATH] -o OUT_PATH [-nb] [-sl SEQLIMIT] [-ex] [-fx]
             [-l LAYERS [LAYERS ...]] [-hd HEADS] [-st SEQSIMTHRESH] -m MODEL_NAME [-pca] [-p PADDING] [-l2]

optional arguments:
  -h, --help            show this help message and exit
  -i FASTA_PATH, --in FASTA_PATH
                        Path to fasta
  -e EMBEDDING_PATH, --emb EMBEDDING_PATH
                        Path to embeddings
  -o OUT_PATH, --outfile OUT_PATH
                        Path to outfile
  -bc, --batch_correct
                        If added, do batch correction on sequences
  -sl SEQLIMIT, --seqlimit SEQLIMIT
                        Limit to n sequences. For testing
  -ex, --exclude        Exclude outlier sequences from initial alignment process
  -fx, --fully_exclude  Additionally exclude outlier sequences from final alignment
  -l LAYERS [LAYERS ...], --layers LAYERS [LAYERS ...]
                        Which layers (of 30 in protbert) to select, default = '-16 -15 -14 -13 -12 -11 -10 -9 -8 -7 -6 -5 -4 -3 -2 -1'
  -hd HEADS, --heads HEADS
                        File will one head identifier per line, format layer1_head3
  -st SEQSIMTHRESH, --seqsimthresh SEQSIMTHRESH
                        Similarity threshold for clustering sequences
  -m MODEL_NAME, --model MODEL_NAME
                        Model name or path to local model
  -pca, --pca_plot      If flagged, output 2D pca plot of amino acid clusters
  -p PADDING, --padding PADDING
                        Number of characters of X to add to start and end of sequence (can be important for
                        fragment sequences), default: 10
  -l2, --headnorm       Take L2 normalization of each head

ex.
```bash
fasta=LDLa.vie.20seqs.fasta
layers='-16 -15 -14 -13 -12 -11 -10 -9 -8 -7 -6 -5 -4 -3 -2 -1'
model=prot_t5_xl_uniref50
suffix=.16layer.t5.aln
vcmsa  -i $fasta -o $fasta.$suffix --layers  $layers  -m $model --exclude --pca_plot


```






