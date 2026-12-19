"""Blend-weight curve for the ensemble figure.

For each partner model, sweeps w in 0..1 and records validation MSE and mean test R^2 of
P = w * other + (1 - w) * enet. The weight is chosen on validation; the test curve is shown
only to display the shape (the reported number is the one at the validation-selected w).

Run: cd main_exp && .venv/bin/python ensemble_curve.py  (writes compare/ensemble_curve.tsv)
"""
import numpy as np
import pandas as pd

from heads import pearson2, run_ridge
from mx_data import ROOT, load_samples, load_targets, load_Y

ENET_DIR = ROOT.parent / "fair_compare" / "enet_val_out"
WGRID = np.round(np.arange(0, 1.0001, 0.05), 3)

samples = load_samples()
tg = load_targets()
one = tg["row_in_gene"] == 1
cols = tg.loc[one, "col"].to_numpy()
genes = tg.loc[one, "gene"].to_numpy()
YALL = load_Y()
Y = YALL[:, cols]
fold = samples["foldid"].to_numpy()
tr, va, te = (np.flatnonzero(f) for f in (fold <= 7, fold == 8, fold >= 9))
sid = samples["sample.id"].to_numpy()


def from_ridge(path):
    out, _ = run_ridge(np.load(path).astype(np.float64), YALL, tr, va, te, refit=False)
    d = out["ridge"]
    return d["P_val"][:, cols], d["P_test"][:, cols]


def from_enet():
    def read(fn, idx):
        d = pd.read_csv(ENET_DIR / fn, sep="\t").set_index("gene").reindex(genes)
        assert d.notna().all().all() and list(d.columns) == list(sid[idx])
        return d.to_numpy().T
    return read("enet_all_valpreds.tsv", va), read("enet_all_preds.tsv", te)


def from_ft():
    runs = sorted((ROOT / "cpgpt_ft" / "vm" / "runs").glob("ft_lr1e-3_wd0.01_s*"))
    return (np.mean([np.load(r / "val_pred.npy") for r in runs], 0)[:, cols].astype(np.float64),
            np.mean([np.load(r / "test_pred.npy") for r in runs], 0)[:, cols].astype(np.float64))


P = {"enet": from_enet(), "ft": from_ft()}
P["pc500"] = from_ridge(ROOT / "reps" / "sweep" / "all_train_pc500.npy")
P["mgpt"] = from_ridge(ROOT / "reps" / "mgpt_factors.npy")
Yv, Yt = Y[va], Y[te]
Bv, Bt = P["enet"]

rows = []
for k in ["pc500", "mgpt", "ft"]:
    Av, At = P[k]
    for w in WGRID:
        rows.append(dict(other=k, w=w,
                         val_mse=float(((w * Av + (1 - w) * Bv - Yv) ** 2).mean()),
                         test_mean_r2=float(pearson2(w * At + (1 - w) * Bt, Yt).mean())))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "compare" / "ensemble_curve.tsv", sep="\t", index=False, float_format="%.5f")
for k, g in df.groupby("other"):
    i = g["val_mse"].idxmin()
    print(f"{k:6s} val-selected w={g.loc[i, 'w']:.2f}  test mean R2 {g.loc[i, 'test_mean_r2']:.4f}"
          f"  (w=0 -> {g[g.w == 0].test_mean_r2.iloc[0]:.4f}, w=1 -> {g[g.w == 1].test_mean_r2.iloc[0]:.4f})")
