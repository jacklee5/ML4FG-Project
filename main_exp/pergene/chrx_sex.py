"""Is the X-chromosome advantage of global models driven by X-inactivation, or by sex?

TCGA-BRCA contains a small number of male patients. In males there is no inactive X, so chrX
methylation separates the sexes almost perfectly and a global representation could be reading
sex rather than X-inactivation skew. This script:

 1. infers sex from XIST expression (bimodal: high in females, near-absent in males),
    cross-checked against mean methylation of the 46 chrY probes;
 2. recomputes per-gene test R^2 for the elastic net, 500 PCs + ridge and MethylGPT factors + ridge
    using FEMALE test samples only;
 3. reports the chrX vs autosome gap before and after removing males.

Run: cd main_exp && .venv/bin/python pergene/chrx_sex.py
Writes pergene/chrx_sex.tsv and pergene/sex_calls.tsv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from heads import pearson2, run_ridge
from mx_data import DATA, ROOT, load_meth_memmap, load_probes, load_samples, load_targets, load_Y

D = Path(__file__).resolve().parent
ENET_DIR = ROOT.parent / "fair_compare" / "enet_val_out"

samples = load_samples()
tg = load_targets()
YALL = load_Y()
fold = samples["foldid"].to_numpy()
tr, va, te = (np.flatnonzero(f) for f in (fold <= 7, fold == 8, fold >= 9))
sid = samples["sample.id"].to_numpy()

# ---- 1. sex calls ----
xist = tg.index[tg["gene"] == "XIST"].to_numpy()
assert len(xist) >= 1, "XIST not among targets"
xcol = int(tg.loc[xist[0], "col"])
x = YALL[:, xcol]
# split at the widest gap in the middle of the sorted values
s = np.sort(x)
lo, hi = int(0.02 * len(s)), int(0.98 * len(s))
gaps = np.diff(s[lo:hi])
thr = s[lo:hi][gaps.argmax()] + gaps.max() / 2
female = x > thr
print(f"XIST threshold {thr:.2f}: {female.sum()} female-like, {(~female).sum()} male-like")

probes = load_probes()
chry = np.flatnonzero(probes["chr"].to_numpy() == "chrY")
meth = load_meth_memmap()
ymeth = np.nanmean(np.asarray(meth[:, chry], dtype=np.float64), axis=1)
print(f"chrY probes: {len(chry)}; mean M-value female-like {np.nanmean(ymeth[female]):.3f}, "
      f"male-like {np.nanmean(ymeth[~female]):.3f}")
auc = (np.mean([np.mean(ymeth[~female] > v) for v in ymeth[female]]))
print(f"separation of the two groups by chrY methylation (AUC) {max(auc, 1 - auc):.3f}")
pd.DataFrame({"sample.id": sid, "xist": x, "chrY_mean_M": ymeth,
              "called_female": female}).to_csv(D / "sex_calls.tsv", sep="\t", index=False,
                                               float_format="%.4f")

print(f"\nmales among the 174 test samples: {(~female[te]).sum()}")
print(f"males among all 873: {(~female).sum()}")

# ---- 2. predictions on test ----
one = tg["row_in_gene"] == 1
cols = tg.loc[one, "col"].to_numpy()
genes = tg.loc[one, "gene"].to_numpy()
chrom = tg.loc[one, "chr"].to_numpy()
Y = YALL[:, cols]


def from_ridge(path):
    out, _ = run_ridge(np.load(path).astype(np.float64), YALL, tr, va, te, refit=False)
    return out["ridge"]["P_test"][:, cols]


def from_enet():
    d = pd.read_csv(ENET_DIR / "enet_all_preds.tsv", sep="\t").set_index("gene").reindex(genes)
    assert list(d.columns) == list(sid[te])
    return d.to_numpy().T


P = {"enet": from_enet(),
     "pc500": from_ridge(ROOT / "reps" / "sweep" / "all_train_pc500.npy"),
     "mgpt": from_ridge(ROOT / "reps" / "mgpt_factors.npy")}

# ---- 3. chrX vs autosome, all test samples then female-only ----
fem_te = female[te]
rows = []
for label, keep in [("all test samples", np.ones(len(te), bool)), ("female test only", fem_te)]:
    n = int(keep.sum())
    r = {k: pearson2(v[keep], Y[te][keep]) for k, v in P.items()}
    for cl, sel in [("autosome", chrom != "chrX"), ("chrX", chrom == "chrX")]:
        rows.append(dict(samples=label, n_samples=n, genes=cl, n_genes=int(sel.sum()),
                         **{k: float(v[sel].mean()) for k, v in r.items()}))
out = pd.DataFrame(rows)
out["pc500_minus_enet"] = out["pc500"] - out["enet"]
out["mgpt_minus_enet"] = out["mgpt"] - out["enet"]
out.to_csv(D / "chrx_sex.tsv", sep="\t", index=False, float_format="%.4f")
print("\n" + out.round(3).to_string(index=False))

# XIST itself
xg = np.flatnonzero(genes == "XIST")
if len(xg):
    i = xg[0]
    print("\nXIST test R^2: " + ", ".join(
        f"{k} {pearson2(v[:, i:i + 1], Y[te][:, i:i + 1])[0]:.3f}" for k, v in P.items()))
