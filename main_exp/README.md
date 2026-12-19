# main_exp: genome-wide expression from a per-sample representation

Predict expression of all 13,982 geneEXPLORE genes (TCGA BRCA) from one vector per sample
(a methylation foundation-model embedding, or a baseline), with a ridge head and a small MLP
head, on one fixed patient-grouped split.

## Split and scoring
- Folds: geneEXPLORE's patient-grouped 10-fold ids (`set.seed(1234)`, same code as the CV script
  and `DeepMethyGene/prepare_data.R`). train = folds 1-7 (612 samples), val = fold 8 (87;
  hyperparameters / early stopping only), test = folds 9-10 (174; 157 primary tumors + 17 normals).
- Per target on test: `test_pearson2` (squared Pearson, 0 if the prediction is constant, as in
  geneEXPLORE) and `test_cod` (1 - SSE/SST). `_pur` columns: the same on the 157 test samples
  that have CPE purity, so every representation is comparable with the purity-only baseline.
- Multi-row genes: 6 genes (CFAP47, CRAMP1, SYNE3, SZT2, UQCC2, WASHC2C) have two expression rows
  in Xena. Both rows are targets (`GENE`, `GENE__2`; 13,988 targets in total). Per-gene summaries
  keep the row with the higher **val** pearson2 (`picked` column) — geneEXPLORE's max-over-rows
  rule without looking at test.

## Setup and run
```bash
cd main_exp
Rscript export_data.R                  # ~30 s; writes data/ (needs GenomicRanges; .Renviron points R at ~/Library/R/library)
python3.11 -m venv .venv && .venv/bin/pip install numpy scipy pandas torch   # already done
.venv/bin/python pc_baseline.py        # ~10 s; reps/pc10|50|200.npy, reps/purity.npy
./run.sh dmg500 results_subset500      # development subset (500 genes), ~1 min
./run.sh all results                   # full experiment (all genes), est. ~5-7 min
# one representation:
.venv/bin/python heads.py --rep reps/my_embedding.npy --name methylgpt --genes all --out results
```
`--genes`: `all`, `dmg500` (the 500 genes of DeepMethyGene/data/genes.csv), `first:N`, or a file of
gene symbols. `--heads ridge mlp`, `--mlp-seeds N` (seed ensemble), `--mlp-dropout`/`--mlp-wd` (grids).

## Plugging in a foundation-model embedding
1. Feed the model the CpGs it expects. `mx_data.meth_beta_for_probes(probe_ids)` returns a
   samples x len(probe_ids) **beta** matrix (beta = 2^M / (1 + 2^M)) in canonical sample order, with
   NaN columns for CpGs not in the data (395,505 450K probes after geneEXPLORE's filtering;
   `data/probes.csv` has id, hg19 chr/pos). Missing values were already imputed (on the M-value
   scale) by geneEXPLORE's preprocessing, so present probes have no NaN.
   Do not use expression or the test labels when building the embedding; if the model is
   fine-tuned, fine-tune on train (and val for early stopping) samples only.
2. Save the embedding as `.npy`, float, shape (n_samples, d):
   - rows in `data/samples.csv` order (873 rows), **or**
   - any order/subset plus `--rep-samples ids.txt` (one `sample.id` per line, e.g.
     `TCGA-3C-AALK-01`, or a csv with a `sample.id` column). Samples absent from the embedding, or
     with any NaN in their row, are dropped from train/val/test (reported in the log as n).
3. `.venv/bin/python heads.py --rep emb.npy --name <model> --genes all`.
   Features are standardized with train statistics inside heads.py; pass the raw embedding.

## Heads
- `ridge`: features standardized on train; one SVD of the train matrix gives val predictions for
  every target x 41 penalties (1e-3 .. 1e7); penalty chosen per target by val MSE; scored on test
  with the **train-only** fit (DeepMethyGene "B" convention; primary number). `ridge_refit`: refit
  on train+val with each target's selected penalty (reported alongside, never used for selection).
  The lower grid edge (1e-3) is effectively unpenalized least squares for standardized features,
  so hitting it is not a grid problem; the log reports the fraction at each edge.
- `mlp`: d -> 256 -> n_targets (one shared GELU hidden layer for all genes), standardized inputs
  and targets, AdamW lr 1e-3, batch 64, early stopping on mean val MSE (patience 30, best-epoch
  weights). Dropout {0, 0.1, 0.3} x weight decay {0.1, 1, 3, 10} chosen by val MSE. Uses MPS if
  available. Note: because the hidden layer is shared, MLP results depend on the target set (a
  500-gene run is not a subset of the all-gene run); ridge is per-target and does not.

## Baselines (`pc_baseline.py`)
- `pc{k}`: exact PCA of all 395,505 standardized M-value probes, fit on train samples only (train
  mean/sd; eigenvectors of the train Gram matrix accumulated in one streaming pass), all samples
  projected. Explained train variance: 10 PCs 45.6%, 50 PCs 62.6%, 200 PCs 80.7%.
- `purity`: CPE purity (1-d; NaN for normals/metastases/unscored -> those samples dropped,
  n train/val/test = 546/78/157).

## Files
- `data/` (export_data.R): `Y.f32` (873 x 13,988 float32, row-major), `targets.csv` (column info,
  `in_dmg500`), `genes.csv` (13,982 genes, `geneEXPLORE_R2_10fold` for reference), `meth.f32`
  (873 x 395,505 float32 M-values, all probes), `probes.csv` (+ `dmg_col`: column in
  DeepMethyGene/data/meth.f32, which holds only the 367,284 probes within +-10 Mb of its 500 genes;
  order verified), `samples.csv` (sample.id, patient.id, sample_type, foldid, split, purity),
  `shapes.txt`.
- `mx_data.py`: loaders, `m_to_beta`, `meth_beta_for_probes`.
- `results*/<rep>/{ridge,ridge_refit,mlp}_per_target.tsv`, `<rep>/summary.tsv`,
  `summary_all.tsv` (appended by each run: mean/median per rep x head, n, seconds, selection info).
