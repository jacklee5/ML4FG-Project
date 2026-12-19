"""PC-baseline sweep: CpG set x PCA fit set x k, each fed through heads.py (ridge + MLP).

CpG sets
  all    every probe in data/meth.f32 (395,505 processed 450K probes, M-values, imputed)
  mgpt   only MethylGPT's CpGs (mgpt_vocab.txt, 49,156 IDs) that are in data/probes.csv
         (44,100 processed probes, M-values, imputed)
PCA fit sets
  train  fit on train samples only (folds 1-7); val/test projected onto the train PCs
  all    fit on all 873 samples (transductive). Control for MethylGPT having been pretrained on
         818 of these samples: the PCs, like the embedding, have "seen" the test methylation
         (never the expression).
Probes are standardized with the fit set's mean/sd (zero-variance probes dropped). PCs come from
the exact eigendecomposition of the fit set's Gram matrix, accumulated in one streaming pass over
meth.f32 (same method as pc_baseline.py):
  K = X_all_std @ X_fit_std^T,  K[fit] = U diag(s^2) U^T,  scores(all) = K @ U[:, :k] / s[:k]

Writes reps/sweep/{set}_{fit}_pc{k}.npy (873 x k, samples.csv order) and
reps/sweep/{set}_{fit}_explained_variance.tsv, then (unless --reps-only) runs
  heads.py --rep reps/sweep/<name>.npy --name <name> --genes <genes> --out <out>
for every combination.

Usage:
  .venv/bin/python pc_sweep.py [--sets all mgpt] [--fits train all] [--ks 10 50 250 500]
                               [--genes all] [--out results_pc_sweep] [--reps-only]
"""
import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from mx_data import ROOT, load_meth_memmap, load_probes, load_samples

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["all", "mgpt"], choices=["all", "mgpt"])
ap.add_argument("--fits", nargs="+", default=["train", "all"], choices=["train", "all"])
ap.add_argument("--ks", type=int, nargs="+", default=[10, 50, 250, 500])
ap.add_argument("--chunk", type=int, default=20000, help="probes per streaming chunk")
ap.add_argument("--genes", default="all", help="passed to heads.py")
ap.add_argument("--out", default=str(ROOT / "results_pc_sweep"))
ap.add_argument("--reps-only", action="store_true", help="compute PCs, skip heads.py")
ap.add_argument("--heads-args", default="", help="extra arguments for heads.py, one string")
args = ap.parse_args()

rep_dir = ROOT / "reps" / "sweep"
rep_dir.mkdir(parents=True, exist_ok=True)
samples = load_samples()
n = len(samples)
fit_idx = {"train": np.flatnonzero(samples["split"].values == "train"), "all": np.arange(n)}
M = load_meth_memmap()
probes = load_probes()
assert len(probes) == M.shape[1]

vocab = set((ROOT / "mgpt_vocab.txt").read_text().split())
cols = {"all": np.arange(M.shape[1]),
        "mgpt": np.flatnonzero(probes["probe"].isin(vocab).values)}
print(f"CpG sets: all={len(cols['all'])}, mgpt={len(cols['mgpt'])} of {len(vocab)} MethylGPT CpGs",
      flush=True)

names = []
for cs in args.sets:
    c = cols[cs]
    for fs in args.fits:
        t0 = time.time()
        fi = fit_idx[fs]
        kmax = max(args.ks)
        assert kmax < len(fi), f"k={kmax} needs more than {len(fi)} fit samples"
        K = np.zeros((n, len(fi)))
        kept = 0
        for a in range(0, len(c), args.chunk):
            X = np.asarray(M[:, c[a:a + args.chunk]], dtype=np.float64)
            mu, sd = X[fi].mean(0), X[fi].std(0, ddof=1)
            keep = sd > 1e-8
            X = (X[:, keep] - mu[keep]) / sd[keep]
            K += X @ X[fi].T
            kept += int(keep.sum())
        G = K[fi]
        ev, U = np.linalg.eigh((G + G.T) / 2)
        o = np.argsort(ev)[::-1]
        ev, U = np.clip(ev[o], 0, None), U[:, o]
        s = np.sqrt(ev[:kmax])
        scores = K @ U[:, :kmax] / s
        assert np.allclose(scores[fi], U[:, :kmax] * s, atol=1e-6 * s[0])
        tot = ev.sum()
        pd.DataFrame({"pc": np.arange(1, kmax + 1), "explained_var_ratio": ev[:kmax] / tot,
                      "cumulative": np.cumsum(ev[:kmax]) / tot}).to_csv(
            rep_dir / f"{cs}_{fs}_explained_variance.tsv", sep="\t", index=False)
        cum = np.cumsum(ev) / tot
        for k in args.ks:
            name = f"{cs}_{fs}_pc{k}"
            np.save(rep_dir / f"{name}.npy", scores[:, :k].astype(np.float32))
            names.append(name)
        print(f"[{cs}/{fs}] {kept} probes, fit n={len(fi)}, cum. var "
              + ", ".join(f"k{k}={cum[k - 1]:.3f}" for k in args.ks)
              + f", {time.time() - t0:.1f}s", flush=True)

if args.reps_only:
    sys.exit(0)
for name in names:
    t0 = time.time()
    cmd = [sys.executable, str(ROOT / "heads.py"), "--rep", str(rep_dir / f"{name}.npy"),
           "--name", name, "--genes", args.genes, "--out", args.out] + args.heads_args.split()
    subprocess.run(cmd, check=True)
    print(f"heads {name}: {time.time() - t0:.1f}s", flush=True)
