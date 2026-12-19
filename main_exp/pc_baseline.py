"""Baseline representations: top principal components of genome-wide methylation, and CPE purity.

PCA is fit on the TRAIN samples only (folds 1-7): every probe is standardized with train mean/sd
(probes with zero train variance are dropped), and the PCs are the exact eigenvectors of the
train Gram matrix. All 873 samples are projected onto the train PCs. One streaming pass over
meth.f32 in probe chunks accumulates K = X_all_std @ X_train_std^T (873 x n_train); then
  G = K[train]  ->  G = U diag(s^2) U^T,   scores(all) = K @ U[:, :k] / s[:k]
which equals projecting onto the right singular vectors V = X_train_std^T U / s, without ever
holding the full standardized matrix (peak memory ~ one chunk).

Writes reps/pc{k}.npy (873 x k float32, canonical sample order), reps/pca_explained_variance.tsv
and reps/purity.npy (873 x 1; NaN where CPE purity is unavailable: normals, metastases, unscored).

Usage: python pc_baseline.py [--ks 10 50 200] [--chunk 20000]
"""
import argparse
import time

import numpy as np
import pandas as pd

from mx_data import ROOT, load_meth_memmap, load_samples

ap = argparse.ArgumentParser()
ap.add_argument("--ks", type=int, nargs="+", default=[10, 50, 200])
ap.add_argument("--chunk", type=int, default=20000, help="probes per streaming chunk")
args = ap.parse_args()

out = ROOT / "reps"
out.mkdir(exist_ok=True)
t0 = time.time()
samples = load_samples()
tr = np.flatnonzero(samples["split"].values == "train")
M = load_meth_memmap()
n, p = M.shape
K = np.zeros((n, len(tr)), dtype=np.float64)
n_kept = 0
for a in range(0, p, args.chunk):
    X = np.asarray(M[:, a:a + args.chunk], dtype=np.float64)
    mu = X[tr].mean(0)
    sd = X[tr].std(0, ddof=1)
    keep = sd > 1e-8
    X = (X[:, keep] - mu[keep]) / sd[keep]
    K += X @ X[tr].T
    n_kept += int(keep.sum())
print(f"Gram pass: {n_kept}/{p} probes with train variance, {time.time() - t0:.1f}s", flush=True)

G = K[tr]
evals, U = np.linalg.eigh((G + G.T) / 2)
order = np.argsort(evals)[::-1]
evals, U = evals[order], U[:, order]
evals = np.clip(evals, 0, None)
s = np.sqrt(evals)
total = evals.sum()                           # = total train variance * (n_train - 1)
kmax = max(args.ks)
scores = K @ U[:, :kmax] / s[:kmax]           # (n, kmax); rows of train = U * s
assert np.allclose(scores[tr], U[:, :kmax] * s[:kmax], atol=1e-6 * s[0])
for k in args.ks:
    np.save(out / f"pc{k}.npy", scores[:, :k].astype(np.float32))
ev = pd.DataFrame({"pc": np.arange(1, kmax + 1), "explained_var_ratio": evals[:kmax] / total,
                   "cumulative": np.cumsum(evals[:kmax]) / total})
ev.to_csv(out / "pca_explained_variance.tsv", sep="\t", index=False)
print("cumulative explained variance (train):",
      {k: round(float(ev.cumulative.iloc[k - 1]), 3) for k in args.ks})

pur = samples["purity"].values.astype(np.float32)[:, None]
np.save(out / "purity.npy", pur)
print(f"purity rep: {np.isfinite(pur).sum()} of {n} samples have CPE purity")
print(f"done in {time.time() - t0:.1f}s")
