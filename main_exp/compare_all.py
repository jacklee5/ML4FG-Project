"""Combine all-gene results on the fixed split into one per-gene table and a summary with paired tests.

Inputs (all scored on the same 174 test samples; "_pur" = the 157 test tumors with CPE purity):
  ../fair_compare/enet_all_out/enet_all_r2.tsv + enet_all_preds.tsv   geneEXPLORE refit (lambda on fold 8)
  results_mgpt/<rep>/<head>_per_target.tsv                           MethylGPT representations
  results_pc_sweep/<rep>/<head>_per_target.tsv                       PC baselines
  results/purity/... if present
Per gene, the target row marked `picked` (best val R2 among expression rows) is used.

Outputs: compare/per_gene_r2.tsv (gene x model), compare/summary.tsv, compare/summary_pur.tsv
Summary columns: mean/median Pearson^2, and for each reference model (enet, best PC, MethylGPT
factors): genes won, mean difference, paired Wilcoxon signed-rank p.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from mx_data import ROOT, load_samples

HEADS = ["ridge", "mlp", "linear", "lasso"]
out = ROOT / "compare"
out.mkdir(exist_ok=True)


def pearson2(p, y):
    if np.var(p) == 0 or np.var(y) == 0:
        return 0.0
    return float(np.corrcoef(p, y)[0, 1] ** 2)


# ---- elastic net
fc = ROOT.parent / "fair_compare" / "enet_all_out"
enet = pd.read_csv(fc / "enet_all_r2.tsv", sep="\t").set_index("gene")
preds = pd.read_csv(fc / "enet_all_preds.tsv", sep="\t", index_col=0)
samples = load_samples().set_index("sample.id")
Y = np.fromfile(ROOT / "data" / "Y.f32", dtype=np.float32)
targets = pd.read_csv(ROOT / "data" / "targets.csv")
Y = Y.reshape(len(samples), -1) if Y.size == len(samples) * len(targets) else None
pur_ids = [s for s in preds.columns if np.isfinite(samples.loc[s, "purity"])]
tab = {"enet": enet["enet_valselect"]}
tab_pur = {}
if Y is not None:
    # recompute enet R2 on the purity subset from its test predictions and the exported targets
    tcol = {t: i for i, t in enumerate(targets["target"].astype(str))}
    rowpos = [samples.index.get_loc(s) for s in pur_ids]
    vals = {}
    for g, r in enet.iterrows():
        t = g if r["row"] == 1 else f"{g}__{int(r['row'])}"
        if t not in tcol:
            continue
        vals[g] = pearson2(preds.loc[g, pur_ids].values, Y[rowpos, tcol[t]])
    tab_pur["enet"] = pd.Series(vals)

# ---- representation x head
for d in ["results_pc_sweep", "results_mgpt", "results_cpgpt", "results"]:
    base = ROOT / d
    if not base.exists():
        continue
    for rep in sorted(p.name for p in base.iterdir() if p.is_dir()):
        for h in HEADS:
            f = base / rep / f"{h}_per_target.tsv"
            if not f.exists():
                continue
            df = pd.read_csv(f, sep="\t")
            df = df[df["picked"]].set_index("gene")
            tab[f"{rep}:{h}"] = df["test_pearson2"]
            tab_pur[f"{rep}:{h}"] = df["test_pearson2_pur"]

R = pd.DataFrame(tab)
Rp = pd.DataFrame(tab_pur)
R.to_csv(out / "per_gene_r2.tsv", sep="\t", float_format="%.5g")
Rp.to_csv(out / "per_gene_r2_pur.tsv", sep="\t", float_format="%.5g")

pcs = [c for c in R.columns if c.startswith(("all_train_pc", "mgpt_train_pc"))]
best_pc = R[pcs].mean().idxmax() if pcs else None
refs = {"enet": "enet", "bestPC": best_pc, "mgpt": "mgpt_factors:ridge"}


def summarize(T):
    rows = []
    for m in T.columns:
        row = {"model": m, "n_genes": int(T[m].notna().sum()), "mean": T[m].mean(), "median": T[m].median()}
        for name, ref in refs.items():
            if ref is None or ref not in T or m == ref:
                continue
            ok = T[[m, ref]].dropna()
            diff = ok[m] - ok[ref]
            row[f"wins_vs_{name}"] = int((diff > 0).sum())
            row[f"meandiff_vs_{name}"] = diff.mean()
            row[f"p_vs_{name}"] = wilcoxon(ok[m], ok[ref]).pvalue if (diff != 0).any() else 1.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


S = summarize(R)
S.to_csv(out / "summary.tsv", sep="\t", index=False, float_format="%.4g")
summarize(Rp).to_csv(out / "summary_pur.tsv", sep="\t", index=False, float_format="%.4g")
print(f"best PC model: {best_pc}; genes in table: {len(R)}")
pd.set_option("display.width", 250)
print(S.round(4).to_string(index=False))
