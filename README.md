# Does DNA methylation predict tumor gene expression, and do methylation foundation models help?

Final project for Columbia ML4FG (Machine Learning for Functional Genomics), by Jack Lee.

I predict the expression of 13,982 genes in TCGA breast cancer (BRCA) from DNA methylation and
compare four kinds of model on one shared train/validation/test split:

| Family | Model | Source |
|---|---|---|
| Local (per gene) | geneEXPLORE elastic net, probes within ±10 Mb of the promoter | published method, refit here |
| Local (per gene) | DeepMethyGene CNN | published method, re-run here on 100 genes |
| Global | top principal components (PCs) of all probes + ridge / MLP head | built here |
| Foundation model | MethylGPT, CpGPT100M, CpGPT2M (frozen embeddings + ridge / MLP head) | published weights, heads built here |
| Foundation model | CpGPT2M fine-tuned end to end | built here |
| Ensemble | validation-weighted blend of the elastic net with PCs / MethylGPT / CpGPT2M | built here |

The metric is the per-gene squared Pearson correlation (R²) on held-out test samples, averaged over genes.

## Main results

Mean test R² over 13,982 genes (174 test samples; the 157 test tumors alone in brackets):

| Model | Mean R² |
|---|---|
| Elastic net (geneEXPLORE, refit) | 0.435 (0.402) |
| 500 PCs + ridge | 0.438 (0.400) |
| MethylGPT factor scores + ridge | 0.386 (0.348) |
| CpGPT2M fine-tuned (3 seeds) | 0.266 (0.212) |
| CpGPT2M frozen + ridge / MLP | 0.202 / 0.226 |
| CpGPT100M frozen + ridge / MLP | 0.169 / 0.182 |
| **Blend: elastic net + 500 PCs (w = 0.45)** | **0.477** |
| Blend: elastic net + MethylGPT (w = 0.35) | 0.466 |

Take-aways:
- Neither foundation model beats a plain 500-PC baseline. Fine-tuning CpGPT2M helps (0.207 to 0.266) but does not close the gap.
- DeepMethyGene's published accuracy (R² 0.64) comes from carrying model weights across cross-validation folds. On held-out samples it scores 0.366, below the elastic net (0.449) on the same 100 genes.
- Local models win for genes whose most informative CpG is near the promoter. Global models win when it is megabases away. Averaging both beats either.

Full tables are in `main_exp/compare/` (`summary.tsv`, `summary_pur.tsv`, `per_gene_r2.tsv`, `ensemble*.tsv`)
and `fair_compare/`. The written report is `report/main.tex`.

## Data and evaluation protocol

- **Data**: TCGA-BRCA from the UCSC Xena hub: 873 samples (783 primary tumors, 85 adjacent normals, 5 metastases; 790 patients), Illumina 450K methylation (395,505 probes after geneEXPLORE preprocessing, M-values), RNA-seq expression, and CPE tumor purity.
- **Split**: geneEXPLORE's patient-grouped 10 folds (`set.seed(1234)`), so a patient's tumor and normal are always in the same fold. Train = folds 1–7 (612 samples). Validation = fold 8 (87; hyperparameters, early stopping, blend weights). Test = folds 9–10 (174), scored once.
- **No label leakage**: nothing that builds a representation uses expression or test labels. PCA is fit on the training samples only. Fine-tuning uses train (and validation for early stopping).
- **Genes with two expression rows** (6 genes): the row with the higher *validation* score is kept.
- **Caveat**: MethylGPT's pretraining data includes 818 of the 873 samples (165 of the 174 test samples), methylation only, never expression. A matched control (PCA fit on all samples vs. training only) shows this access gives no benefit here.

## Repository map

```
geneEXPLORER/   authors' R code (patched to run locally / on Google Cloud, chunked and resumable)
DeepMethyGene/  prepare_data.R (data export), train.py (variants A = as published, B = corrected,
                C = published 5-fold loop with weight carry-over)
fair_compare/   elastic net refit on the fixed split, baselines, summary tables
main_exp/       the main all-gene experiment (start with main_exp/README.md)
  export_data.R          export data/ from the geneEXPLORE preprocessing
  mx_data.py             data loaders shared by all scripts
  pc_baseline.py, pc_sweep.py   PC representations
  heads.py               ridge, lasso and MLP heads on any per-sample representation
  extract_mgpt_beta.py, embed_mgpt.py   MethylGPT embeddings
  cpgpt/                 CpGPT100M embedding (GPU)
  cpgpt_ft/              CpGPT2M fine-tuning: CpG selection, training grid, scoring (GPU)
  compare_all.py         merge every result into compare/*.tsv
  ensemble*.py           blends
  pergene/               per-gene feature analysis (which genes favor local vs. global)
cloud/          Google Cloud VM scripts (geneEXPLORE on CPU, DeepMethyGene and CpGPT on GPU)
report/         final report (main.tex), figure and slide scripts, figures
eda/            early data exploration
```

## How to reproduce

**Data and large files are not in this repository** (they are multi-GB). They are in this Google Drive
folder: **https://drive.google.com/drive/folders/1AkW6oPmtYY7f0LHLfL-KH3Zd2JJE9tR8**. It contains one
archive, `ML4FG-Project-data.zip` (1.2 GB). Download it and unzip it in the repository root so the
files land at the same relative paths:

- `main_exp/data/`: the processed data every model starts from. `meth.f32` (873 samples × 395,505
  probes, M-values), `Y.f32` (expression, 13,988 targets), `samples.csv` (patient, fold, split,
  purity), `targets.csv`, `genes.csv`, `probes.csv`, and the MethylGPT-vocabulary beta values
  (`mgpt_beta.f32` and its `mgpt_beta_*` files).
- `main_exp/reps/`: the sample embeddings and PCs.
- `main_exp/compare/`, `main_exp/results_*`, and the `fair_compare` summary tables: every result
  table. The figures are made from these.
- `fair_compare/enet_all_out` and `enet_val_out`: the elastic-net test and validation predictions.
- `main_exp/cpgpt_ft/vm/`: the CpGPT2M fine-tuning results.

The raw UCSC Xena downloads and `BRCA.data.Rdata` are not included. The Xena files are public.
`geneEXPLORER/read.data.preprocessing_function_infinite.r` turns them into `BRCA.data.Rdata`, and
`main_exp/export_data.R` then rebuilds `data/` from that file. The foundation-model weights come from their authors:
MethylGPT v1.1.2 (`main_exp/external/methylgpt-1.1/`, see `main_exp/embed_mgpt.py`) and CpGPT
(downloaded by `main_exp/cpgpt/embed_cpgpt.py`).

Environment: Python 3.11 with numpy, scipy, pandas, scikit-learn, torch, matplotlib, python-pptx
(`main_exp/.venv`); R with GenomicRanges, glmnet, REMP (each R folder's `.Renviron` points R at
`~/Library/R/library`). GPU steps ran on Google Cloud (`cloud/`).

```bash
cd main_exp
Rscript export_data.R                      # data/ from geneEXPLORE preprocessing (~30 s)
.venv/bin/python pc_baseline.py            # PC representations
./run.sh all results                       # ridge + MLP heads, all genes (minutes)
.venv/bin/python heads.py --rep reps/<embedding>.npy --name <name> --genes all --out results
.venv/bin/python compare_all.py            # merge every result into compare/
.venv/bin/python ensemble.py && .venv/bin/python ensemble3.py && .venv/bin/python ensemble_curve.py
```

Figures and slides (they only read the result tables):

```bash
main_exp/.venv/bin/python report/make_figs.py
main_exp/.venv/bin/python report/make_figs_transformer.py
cd main_exp && .venv/bin/python ../report/make_fig6_distance.py && .venv/bin/python ../report/make_fig7_blend.py
main_exp/.venv/bin/python report/make_slides.py
```

Expensive steps: the geneEXPLORE all-gene run takes hours (`geneEXPLORER/`, `fair_compare/enet_fixed_split_all.R`),
and CpGPT embedding and fine-tuning need a GPU (`cloud/cpgpt*.sh`, `main_exp/cpgpt_ft/`).

## Code notes

- Every script starts with a docstring that says what it reads, what it writes and how to run it.
- Splits come from `data/samples.csv` (columns `foldid`, `split`). All scripts read the split from there, so every model sees the same samples.
- Ridge and lasso heads pick a penalty per gene on the validation fold. The MLP head shares one hidden layer across genes, so its results depend on the gene set.
- `fair_compare/enet_valpreds.R` is a copy of `enet_fixed_split_all.R` that also writes validation predictions (needed for blending). Keep the two in sync.

## References

The two foundation-model papers are MethylGPT (Ying et al.) and CpGPT (de Lima Camillo et al.). The
local baselines are geneEXPLORE (Kim et al.) and DeepMethyGene. The full list is in `report/references.tex`.
