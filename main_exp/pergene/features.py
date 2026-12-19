"""Per-gene features for explaining per-gene test R^2 (step 3 of the report plan).

All data-derived features use TRAIN samples only (folds 1-7, n=612), so nothing about the test
samples enters the explanatory variables. Output: pergene/features.tsv (one row per target column).

Features
  n_window        CpG probes within +-10 Mb of the TSS (geneEXPLORE's input size)
  n_prom          probes in the 2 kb promoter (geneEXPLORE's probe.per.promoter)
  prom_island     fraction of promoter probes in a CpG island (Illumina annotation)
  expr_mean/sd    expression mean / SD
  tn_effect       |tumor - normal| mean expression difference / pooled SD
  purity_r        |Pearson r| of expression with CPE purity, train tumors
  prom_meth_sd    mean SD of promoter-probe M-values
  r_prom          max |r| between expression and a promoter probe
  r_near          max |r| over window probes within 10 kb of the TSS
  r_distal        max |r| over window probes 1-10 Mb from the TSS
  n_r03           window probes with |r| > 0.3
  dist_best       distance (bp) from TSS to the window probe with the highest |r|
Run: cd main_exp && .venv/bin/python pergene/features.py
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mx_data as mx

OUT = Path(__file__).resolve().parent
W = 10_000_000

samples = mx.load_samples()
tr = np.where(samples["split"].values == "train")[0]
st = samples["sample_type"].values[tr]
targets = mx.load_targets()
probes = mx.load_probes()
M = mx.load_meth_memmap()
Y = mx.load_Y()[tr].astype(np.float64)

def zscore(A):
    A = A - A.mean(0)
    sd = A.std(0)
    sd[sd == 0] = np.nan
    return A / sd, sd

Yz, ysd = zscore(Y)
n = len(tr)

feat = pd.DataFrame({"target": targets["target"], "gene": targets["gene"], "chr": targets["chr"]})
feat["expr_mean"] = Y.mean(0)
feat["expr_sd"] = ysd
norm = st == "11"
tum = ~norm
pooled = np.sqrt(((Y[norm].var(0) * (norm.sum() - 1)) + Y[tum].var(0) * (tum.sum() - 1)) / (n - 2))
feat["tn_effect"] = np.abs(Y[tum].mean(0) - Y[norm].mean(0)) / pooled
pur = samples["purity"].values[tr]
ok = ~np.isnan(pur)
pz = (pur[ok] - pur[ok].mean()) / pur[ok].std()
Yt, _ = zscore(Y[ok])
feat["purity_r"] = np.abs(pz @ Yt / ok.sum())

# promoter probes
pp = pd.read_csv(OUT / "promoter_probes.tsv", sep="\t")
pcol = dict(zip(probes["probe"], probes["col"]))
pp["col"] = pp["probe"].map(pcol)
pp = pp.dropna(subset=["col"])
pp["col"] = pp["col"].astype(int)
g_n = pp.groupby("gene").size()
g_isl = pp.assign(isl=pp["relation_to_island"] == "Island").groupby("gene")["isl"].mean()
feat["n_prom"] = feat["gene"].map(g_n).fillna(0).astype(int)
feat["prom_island"] = feat["gene"].map(g_isl)

for c in ["n_window", "prom_meth_sd", "r_prom", "r_near", "r_distal", "n_r03", "dist_best"]:
    feat[c] = np.nan

pos = probes["pos"].values
for ch in sorted(targets["chr"].unique()):
    ti = np.where(targets["chr"].values == ch)[0]
    pi = np.where(probes["chr"].values == ch)[0]
    if len(pi) == 0:
        continue
    X = np.asarray(M[:, pi], dtype=np.float64)[tr]
    Xz, xsd = zscore(X)
    R = np.abs(Xz.T @ Yz[:, ti]) / n  # probes x genes
    R = np.nan_to_num(R)
    d = np.abs(pos[pi][:, None] - targets["tss_start"].values[ti][None, :])
    inw = d <= W
    Rw = np.where(inw, R, 0.0)
    feat.loc[ti, "n_window"] = inw.sum(0)
    feat.loc[ti, "n_r03"] = (Rw > 0.3).sum(0)
    feat.loc[ti, "r_near"] = np.where(d <= 10_000, R, 0).max(0)
    feat.loc[ti, "r_distal"] = np.where((d >= 1_000_000) & inw, R, 0).max(0)
    feat.loc[ti, "dist_best"] = d[Rw.argmax(0), np.arange(len(ti))]
    # promoter-probe features
    loc = {c: k for k, c in enumerate(pi)}
    for j, t in enumerate(ti):
        cols = pp.loc[pp["gene"] == targets["gene"].values[t], "col"].values
        ks = [loc[c] for c in cols if c in loc]
        if ks:
            feat.loc[t, "r_prom"] = R[ks, j].max()
            feat.loc[t, "prom_meth_sd"] = xsd[ks].mean()
    print(ch, len(ti), len(pi), flush=True)

feat.to_csv(OUT / "features.tsv", sep="\t", index=False)
print(feat.describe().T.to_string())
