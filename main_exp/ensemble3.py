"""Three-way blend: geneEXPLORE elastic net + global PCs + MethylGPT factor scores.

P = w_enet * enet + w_pc * pc500 + w_mgpt * mgpt, weights on a simplex grid (step 0.05),
one weight vector for all genes, chosen by total VALIDATION MSE. Test scored once.
Reported alongside the best two-way blend and each component alone.

Run: cd main_exp && .venv/bin/python ensemble3.py   (writes compare/ensemble3.tsv)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from heads import pearson2, run_ridge
from mx_data import ROOT, load_samples, load_targets, load_Y

OUT = ROOT / "compare"
ENET_DIR = ROOT.parent / "fair_compare" / "enet_val_out"
STEP = 0.05

samples = load_samples()
tg = load_targets()
one = tg["row_in_gene"] == 1
cols = tg.loc[one, "col"].to_numpy()
genes = tg.loc[one, "gene"].to_numpy()
YALL = load_Y()
Y = YALL[:, cols]
fold = samples["foldid"].to_numpy()
tr = np.flatnonzero(fold <= 7)
va = np.flatnonzero(fold == 8)
te = np.flatnonzero(fold >= 9)
sid = samples["sample.id"].to_numpy()


def from_ridge(path):
    X = np.load(path).astype(np.float64)
    out, _ = run_ridge(X, YALL, tr, va, te, refit=False)
    d = out["ridge"]
    return d["P_val"][:, cols], d["P_test"][:, cols]


def from_enet():
    def read(fn, idx):
        d = pd.read_csv(ENET_DIR / fn, sep="\t").set_index("gene").reindex(genes)
        assert d.notna().all().all() and list(d.columns) == list(sid[idx])
        return d.to_numpy().T
    return read("enet_all_valpreds.tsv", va), read("enet_all_preds.tsv", te)


print("building component predictions ...")
P = {"enet": from_enet()}
P["pc500"] = from_ridge(ROOT / "reps" / "sweep" / "all_train_pc500.npy")
P["mgpt"] = from_ridge(ROOT / "reps" / "mgpt_factors.npy")
names = ["enet", "pc500", "mgpt"]
Av = np.stack([P[n][0] for n in names])        # (3, n_val, n_genes)
At = np.stack([P[n][1] for n in names])
Yv, Yt = Y[va], Y[te]

grid = []
k = int(round(1 / STEP))
for i in range(k + 1):
    for j in range(k + 1 - i):
        grid.append((i / k, j / k, (k - i - j) / k))
grid = np.array(grid)
print(f"{len(grid)} weight vectors on the simplex (step {STEP})")

best, best_mse = None, np.inf
for w in grid:
    mse = ((np.tensordot(w, Av, axes=1) - Yv) ** 2).mean()
    if mse < best_mse:
        best_mse, best = mse, w
print(f"validation-selected weights: enet {best[0]:.2f}, pc500 {best[1]:.2f}, mgpt {best[2]:.2f}"
      f"  (val MSE {best_mse:.4f})")

rows = []
r_enet = pearson2(At[0], Yt)
for label, w in [("enet alone", np.array([1, 0, 0])),
                 ("pc500 alone", np.array([0, 1, 0])),
                 ("mgpt alone", np.array([0, 0, 1])),
                 ("enet+pc500 (val w)", np.array([0.55, 0.45, 0])),
                 ("equal thirds (untuned)", np.array([1 / 3, 1 / 3, 1 / 3])),
                 ("three-way (val w)", best)]:
    r = pearson2(np.tensordot(w, At, axes=1), Yt)
    d = r - r_enet
    rows.append(dict(model=label, w_enet=w[0], w_pc500=w[1], w_mgpt=w[2],
                     mean=r.mean(), median=np.median(r), mean_vs_enet=d.mean(),
                     wins_vs_enet=int((d > 0).sum()), wins_05=int((d > 0.05).sum()),
                     losses_05=int((d < -0.05).sum())))
s = pd.DataFrame(rows)
s.to_csv(OUT / "ensemble3.tsv", sep="\t", index=False, float_format="%.4f")
print("\n" + s.to_string(index=False))
