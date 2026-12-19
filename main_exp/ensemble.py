"""Does blending geneEXPLORE (elastic net) with a global/transformer model beat the elastic net alone?

Components (all predictions in original expression units, one row per gene):
  enet    geneEXPLORE elastic net, +-10 Mb window      fair_compare/enet_val_out/*
  pc500   500 train-fit PCs + ridge                    reps/sweep/all_train_pc500.npy
  mgpt    MethylGPT factor scores + ridge              reps/mgpt_factors.npy
  ft      fine-tuned CpGPT2M, linear head (3 seeds)    cpgpt_ft/vm/runs/ft_lr1e-3_wd0.01_s*

Blend: P = w * other + (1 - w) * enet, w on a 0..1 grid.
  global    one w for all genes, chosen by total validation MSE
  pergene   each gene's own w, chosen by that gene's validation MSE
  oracle    each gene's w chosen on TEST -- upper bound only, never a result
Test is scored once per blend. Validation = fold 8 (87 samples), never used for anything else.

Run: cd main_exp && .venv/bin/python ensemble.py
Writes compare/ensemble.tsv (summary) and compare/ensemble_per_gene.tsv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from heads import pearson2, run_ridge
from mx_data import ROOT, load_samples, load_targets, load_Y

OUT = ROOT / "compare"
ENET_DIR = ROOT.parent / "fair_compare" / "enet_val_out"
WGRID = np.round(np.arange(0, 1.0001, 0.05), 3)

samples = load_samples()
tg = load_targets()
one = tg["row_in_gene"] == 1                      # one target per gene (6 genes have 2 rows)
cols = tg.loc[one, "col"].to_numpy()
genes = tg.loc[one, "gene"].to_numpy()
YALL = load_Y()
Y = YALL[:, cols]
fold = samples["foldid"].to_numpy()
tr = np.flatnonzero(fold <= 7)
va = np.flatnonzero(fold == 8)
te = np.flatnonzero(fold >= 9)
sid = samples["sample.id"].to_numpy()
print(f"{len(genes)} genes; train {len(tr)}, val {len(va)}, test {len(te)}")


def from_ridge(path):
    X = np.load(path).astype(np.float64)
    out, _ = run_ridge(X, YALL, tr, va, te, refit=False)
    d = out["ridge"]
    return d["P_val"][:, cols], d["P_test"][:, cols]


def from_enet():
    def read(fn, idx):
        d = pd.read_csv(ENET_DIR / fn, sep="\t").set_index("gene")
        d = d.reindex(genes)
        assert d.notna().all().all(), f"{fn}: missing genes"
        assert list(d.columns) == list(sid[idx]), f"{fn}: sample order"
        return d.to_numpy().T
    return read("enet_all_valpreds.tsv", va), read("enet_all_preds.tsv", te)


def from_ft():
    runs = sorted((ROOT / "cpgpt_ft" / "vm" / "runs").glob("ft_lr1e-3_wd0.01_s*"))
    assert len(runs) == 3, runs
    Pv = np.mean([np.load(r / "val_pred.npy") for r in runs], 0)[:, cols]
    Pt = np.mean([np.load(r / "test_pred.npy") for r in runs], 0)[:, cols]
    return Pv.astype(np.float64), Pt.astype(np.float64)


print("building component predictions ...")
P = {"enet": from_enet(), "ft": from_ft()}
P["pc500"] = from_ridge(ROOT / "reps" / "sweep" / "all_train_pc500.npy")
P["mgpt"] = from_ridge(ROOT / "reps" / "mgpt_factors.npy")

Yv, Yt = Y[va], Y[te]
base = {k: pearson2(v[1], Yt) for k, v in P.items()}
for k, r in base.items():
    print(f"  {k:6s} val MSE {((P[k][0] - Yv) ** 2).mean():.4f}   test mean R2 {r.mean():.4f}")

rows, per_gene = [], {"gene": genes, "enet": base["enet"]}
for k in ["pc500", "mgpt", "ft"]:
    Av, At = P[k]
    Bv, Bt = P["enet"]
    # (n_w, n_samples, n_genes)
    Vv = np.stack([w * Av + (1 - w) * Bv for w in WGRID])
    mse = ((Vv - Yv) ** 2).mean(1)                       # (n_w, n_genes)
    del Vv
    gi = mse.sum(1).argmin()
    wg = WGRID[gi]
    pg = WGRID[mse.argmin(0)]                            # per-gene weights

    r_global = pearson2(wg * At + (1 - wg) * Bt, Yt)
    Pt_pg = pg * At + (1 - pg) * Bt
    r_pergene = pearson2(Pt_pg, Yt)
    r_half = pearson2(0.5 * At + 0.5 * Bt, Yt)
    r_oracle = np.stack([pearson2(w * At + (1 - w) * Bt, Yt) for w in WGRID]).max(0)

    for name, r, extra in [("global", r_global, f"w={wg}"),
                           ("pergene", r_pergene, f"median w={np.median(pg):.2f}"),
                           ("half", r_half, "w=0.5 (untuned)"),
                           ("oracle_test", r_oracle, "upper bound, test-chosen")]:
        d = r - base["enet"]
        rows.append(dict(other=k, blend=name, setting=extra, mean=r.mean(), median=np.median(r),
                         mean_vs_enet=d.mean(), wins_vs_enet=int((d > 0).sum()),
                         wins_05=int((d > 0.05).sum()), losses_05=int((d < -0.05).sum()),
                         mean_vs_best=r.mean() - max(base["enet"].mean(), base[k].mean())))
    per_gene[f"{k}_alone"] = base[k]
    per_gene[f"{k}_blend_global"] = r_global
    per_gene[f"{k}_blend_pergene"] = r_pergene
    per_gene[f"{k}_w_pergene"] = pg

s = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
s.to_csv(OUT / "ensemble.tsv", sep="\t", index=False, float_format="%.4f")
pd.DataFrame(per_gene).to_csv(OUT / "ensemble_per_gene.tsv", sep="\t", index=False,
                              float_format="%.5f")
print("\n" + s.to_string(index=False))
print(f"\nenet alone: mean {base['enet'].mean():.4f}, median {np.median(base['enet']):.4f}")
