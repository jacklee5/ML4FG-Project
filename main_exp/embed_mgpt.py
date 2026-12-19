"""Embed the 873 study samples with MethylGPT 1.1 (stage="final", CPU).

Inputs:  data/mgpt_beta.f32 (+ cpgs/shape files, from extract_mgpt_beta.py), external/methylgpt-1.1 bundle.
Outputs (reps/, samples.csv row order):
  mgpt_final.npy    873 x 2048  model.embed(betas, stage="final")
  mgpt_factors.npy  873 x 1536  model.factor_scores(betas)  (natural scale)
  mgpt_encoder.npy  873 x 512   last 512 columns of mgpt_final (pooled encoder tokens, sum_norm(z.mean(1)))

Layout of embed() (model.py, MethylGPTNet.embedding):
  torch.cat([s / sqrt(core.lam), sum_norm(z.mean(1))], -1)  ->  [1536 standardized factor scores | 512 encoder]

Every sample is independent in embed(): PPCACore.posterior solves one Cholesky system per row with
fixed pretrained mu/V/lam/sigma2; the encoder has only LayerNorm (per token) and attention within a
sample. To avoid computing the expensive posterior twice, the main loop computes s once per batch
and calls the package's own _encode(x, s=s) (what embed() does internally); the script checks on a
few samples that this equals model.embed()/model.factor_scores() exactly, and that a sample's
embedding does not change with the other samples in its batch.

Usage (from main_exp/): OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv_mgpt/bin/python embed_mgpt.py
"""
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)
from methylgpt import MethylGPT  # noqa: E402

from extract_mgpt_beta import load_mgpt_beta  # noqa: E402

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "external" / "methylgpt-1.1"
REPS = ROOT / "reps"
BATCH = 8


def main():
    t0 = time.time()
    X, cpgs, ids = load_mgpt_beta(mmap=False)
    betas = pd.DataFrame(X, index=ids, columns=cpgs)
    print(f"betas {betas.shape}, NaN frac {np.isnan(X).mean():.4f}", flush=True)

    model = MethylGPT.from_pretrained(BUNDLE, device="cpu")
    print(f"loaded bundle in {time.time() - t0:.0f}s; age members: {[m.name for m in model.age_members]}; "
          f"core rank {model.core.rank}, d={model.config['architecture']['d']}", flush=True)

    M = model._matrix(betas)  # n x 49156 vocab order, NaN = unobserved (package's own preprocessing)
    n = len(M)
    E = np.empty((n, model.core.rank + model.config["architecture"]["d"]), np.float32)
    S = np.empty((n, model.core.rank), np.float32)
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, n, BATCH):
            x = torch.from_numpy(M[i:i + BATCH])
            s = model.core.posterior(x, torch.isfinite(x).float())
            _, _, e = model._encode(x, None, s)
            E[i:i + BATCH] = e.float().numpy()
            S[i:i + BATCH] = s.numpy()
            if (i // BATCH) % 10 == 0:
                el = time.time() - t1
                print(f"  {i + len(x)}/{n}  {el:.0f}s  ({el / (i + len(x)):.2f}s/sample)", flush=True)
    t_emb = time.time() - t1
    print(f"embedded {n} samples in {t_emb:.0f}s ({t_emb / n:.2f}s/sample)", flush=True)

    # ---- checks against the public API, and batch independence
    chk = [0, 1, 2, 500, 872]
    sub = betas.iloc[chk]
    e_api = model.embed(sub, stage="final").to_numpy()
    f_api = model.factor_scores(sub).to_numpy()
    print(f"check vs model.embed():         max|diff| {np.abs(e_api - E[chk]).max():.2e}")
    print(f"check vs model.factor_scores(): max|diff| {np.abs(f_api - S[chk]).max():.2e}")
    e_single = np.concatenate([model.embed(betas.iloc[[k]], stage="final").to_numpy() for k in chk])
    print(f"batch independence (alone vs batch of {len(chk)}): max|diff| {np.abs(e_single - e_api).max():.2e}")
    lam = model.core.lam.numpy()
    print(f"layout check: emb[:, :1536] vs factors/sqrt(lam): max|diff| {np.abs(E[:, :1536] - S / np.sqrt(lam)).max():.2e}")

    REPS.mkdir(exist_ok=True)
    np.save(REPS / "mgpt_final.npy", E)
    np.save(REPS / "mgpt_factors.npy", S)
    np.save(REPS / "mgpt_encoder.npy", E[:, 1536:].copy())

    # ---- sanity
    samples = pd.read_csv(ROOT / "data" / "samples.csv")
    normal = samples["sample_type"].astype(str).str.zfill(2).eq("11").values
    for name, A in (("final", E), ("factors", S), ("encoder", E[:, 1536:])):
        sd = A.std(0)
        Z = (A - A.mean(0)) / np.where(sd > 0, sd, 1)
        u, sv, _ = np.linalg.svd(Z, full_matrices=False)
        pc1 = u[:, 0] * sv[0]
        diff = pc1[normal].mean() - pc1[~normal].mean()
        # AUC of PC1 for normal vs tumor (orientation-free)
        r = pd.Series(pc1).rank().values
        auc = (r[normal].sum() - normal.sum() * (normal.sum() + 1) / 2) / (normal.sum() * (~normal).sum())
        print(f"[{name}] shape {A.shape} finite {np.isfinite(A).all()} const-cols {(sd < 1e-8).sum()} "
              f"min-sd {sd.min():.3g} | PC1 var frac {sv[0]**2 / (sv**2).sum():.3f}, "
              f"normal(n={normal.sum()})-tumor PC1 mean diff {diff:.2f}, AUC {max(auc, 1 - auc):.3f}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
