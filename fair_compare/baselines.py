"""Simple baselines on DeepMethyGene's fixed split (folds 1-7 train, 8 val, 9-10 test), 100 DMG genes.

pc{k}  (k = 10, 50, 200): PCA of the genome-wide methylation matrix (all 367,284 probes in
       DeepMethyGene/data/meth.f32, i.e. the union of the 500 exported genes' +-10 Mb windows),
       each probe standardized with TRAIN mean/sd, PCs computed from TRAIN samples only (via the
       612 x 612 Gram matrix), val/test projected onto them. Then ridge regression per gene from the
       top-k PC scores (standardized with train sd) to y, penalty chosen per gene on val from a
       log grid, model fit on train only, scored once on test. All genes in one multi-output solve.
purity: OLS y ~ CPE purity on train primary tumors (sample type 01) with a CPE score; scored on
       the test samples with CPE (all of them primary tumors).
Score = squared Pearson r on test (0 if predictions are constant).

Usage (from repo root): DeepMethyGene/.venv/bin/python fair_compare/baselines.py
Writes fair_compare/out/baseline_r2.tsv, baseline_preds.tsv, baseline_timing.txt
"""
import os
import time

import numpy as np
import pandas as pd

D = "DeepMethyGene/data"
OUT = "fair_compare/out"
os.makedirs(OUT, exist_ok=True)
KS = (10, 50, 200)
LAMBDAS = np.logspace(-3, 5, 81)  # ridge penalty grid (on standardized PCs, sum-of-squares loss)


def r2(p, y):
    if np.std(p) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(p, y)[0, 1] ** 2)


genes = list(dict.fromkeys(pd.read_csv("DeepMethyGene/cloud_results/dmg_bf16.tsv", sep="\t").gene))
samples = pd.read_csv(f"{D}/samples.csv")
expr = pd.read_csv(f"{D}/expr.csv", index_col=0)
assert list(expr.index) == list(samples["sample.id"])
split = samples["split"].values
tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
Y = expr[genes].values.astype(np.float64)  # samples x genes
sid = samples["sample.id"].values
print("split sizes", len(tr), len(va), len(te), flush=True)
timing, rows, preds = {}, {g: {"gene": g} for g in genes}, []

# ---------------- purity baseline ----------------
t0 = time.time()
pur = pd.read_csv("geneEXPLORER/purity_CPE_BRCA.csv")
pur["k"] = pur["Sample.ID"].str[:15]
pur = pur.drop_duplicates("k")  # first match, like R's match()
cpe = pd.Series(pur.CPE.values, index=pur.k).reindex(sid).values
is01 = pd.Series(sid).str[13:15].values == "01"
has = ~np.isnan(cpe) & is01
trp, tep = tr[has[tr]], te[has[te]]
print(f"purity: train tumors with CPE {len(trp)}, test with CPE {len(tep)} "
      f"(test samples with CPE that are not 01: {(~np.isnan(cpe[te]) & ~is01[te]).sum()})", flush=True)
x = cpe[trp]
b = ((x - x.mean())[:, None] * (Y[trp] - Y[trp].mean(0))).sum(0) / ((x - x.mean()) ** 2).sum()
a = Y[trp].mean(0) - b * x.mean()
P = a + np.outer(cpe[tep], b)
for j, g in enumerate(genes):
    rows[g]["purity"] = r2(P[:, j], Y[tep, j])
    preds.append(pd.DataFrame({"gene": g, "model": "purity", "sample.id": sid[tep], "y": Y[tep, j], "pred": P[:, j]}))
timing["purity"] = time.time() - t0

# ---------------- genome-wide PCA (train only) ----------------
t0 = time.time()
shape = dict(l.split() for l in open(f"{D}/meth.shape"))
n_s, n_p = int(shape["n_samples"]), int(shape["n_probes"])
M = np.fromfile(f"{D}/meth.f32", dtype=np.float32).reshape(n_s, n_p)  # 1.28 GB
C = np.zeros((n_s, len(tr)))  # Z_all @ Z_train^T, accumulated over probe chunks
n_const = 0
for c0 in range(0, n_p, 20000):
    Z = M[:, c0:c0 + 20000].astype(np.float64)
    mu, sd = Z[tr].mean(0), Z[tr].std(0, ddof=1)
    n_const += int((sd == 0).sum())
    sd[sd == 0] = np.inf  # constant-in-train probes contribute nothing
    Z = (Z - mu) / sd
    C += Z @ Z[tr].T
del M, Z
G = C[tr]
evals, U = np.linalg.eigh(G)
order = np.argsort(evals)[::-1]
evals, U = evals[order], U[:, order]
kmax = max(KS)
S = np.sqrt(np.clip(evals[:kmax], 0, None))
scores = C @ U[:, :kmax] / S  # train rows == U S exactly; val/test = projection onto train PCs
assert np.allclose(scores[tr], U[:, :kmax] * S)
var_expl = evals / evals.sum()
timing["pca"] = time.time() - t0
print(f"PCA done in {timing['pca']:.0f}s; constant probes {n_const}; var explained by top 10/50/200: "
      f"{var_expl[:10].sum():.3f}/{var_expl[:50].sum():.3f}/{var_expl[:200].sum():.3f}", flush=True)

# ---------------- ridge from top-k PCs, penalty per gene on val ----------------
for k in KS:
    t0 = time.time()
    F = scores[:, :k]
    fm, fs = F[tr].mean(0), F[tr].std(0, ddof=1)
    F = (F - fm) / fs
    ym = Y[tr].mean(0)
    Ftr, Yc = F[tr], Y[tr] - ym
    u, s, vt = np.linalg.svd(Ftr, full_matrices=False)
    uty = u.T @ Yc  # k x genes
    val_mse = np.empty((len(LAMBDAS), len(genes)))
    for li, lam in enumerate(LAMBDAS):
        B = vt.T @ ((s / (s ** 2 + lam))[:, None] * uty)
        val_mse[li] = ((F[va] @ B + ym - Y[va]) ** 2).mean(0)
    best = val_mse.argmin(0)
    for j, g in enumerate(genes):
        lam = LAMBDAS[best[j]]
        bj = vt.T @ ((s / (s ** 2 + lam)) * uty[:, j])
        p = F[te] @ bj + ym[j]
        rows[g][f"pc{k}"] = r2(p, Y[te, j])
        rows[g][f"pc{k}_lambda"] = lam
        preds.append(pd.DataFrame({"gene": g, "model": f"pc{k}", "sample.id": sid[te], "y": Y[te, j], "pred": p}))
    timing[f"ridge_pc{k}"] = time.time() - t0
    edge = np.isin(best, [0, len(LAMBDAS) - 1]).sum()
    print(f"pc{k}: mean test R2 {np.mean([rows[g][f'pc{k}'] for g in genes]):.3f}; "
          f"{edge} genes chose a grid-edge lambda", flush=True)

pd.DataFrame(list(rows.values())).to_csv(f"{OUT}/baseline_r2.tsv", sep="\t", index=False)
pd.concat(preds).to_csv(f"{OUT}/baseline_preds.tsv", sep="\t", index=False, float_format="%.6f")
with open(f"{OUT}/baseline_timing.txt", "w") as f:
    for k, v in timing.items():
        f.write(f"{k}\t{v:.2f}\n")
np.save(f"{OUT}/pca_var_explained.npy", var_expl)
print(timing)
