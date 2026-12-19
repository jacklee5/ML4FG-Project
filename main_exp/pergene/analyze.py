"""Which gene features explain per-gene test R^2?  (needs pergene/features.tsv and compare/per_gene_r2.tsv)

Outcomes: test Pearson^2 (174 samples) of the elastic net, 500-PC ridge and MethylGPT-factor ridge,
and the per-gene differences PC500 - enet and MethylGPT - enet.
1. Spearman correlation of each feature with each outcome            -> spearman.tsv
2. Gradient-boosted trees predicting each outcome from feature groups,
   chromosome-grouped 5-fold CV (held-out R^2 = variance in per-gene R^2 explained) -> cv_r2.tsv
3. Permutation importance (held-out folds) for the full model         -> importance.tsv
4. Binned summaries for the figures                                   -> bins.tsv
Run: cd main_exp && .venv/bin/python pergene/analyze.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

D = Path(__file__).resolve().parent
ROOT = D.parent

f = pd.read_csv(D / "features.tsv", sep="\t")
f = f[~f["target"].str.contains("__")].set_index("gene")  # first row of the 6 two-row genes
r2 = pd.read_csv(ROOT / "compare" / "per_gene_r2.tsv", sep="\t").set_index("gene")
y = pd.DataFrame({
    "enet": r2["enet"],
    "pc500": r2["all_train_pc500:ridge"],
    "mgpt": r2["mgpt_factors:ridge"],
})
y["pc500_minus_enet"] = y["pc500"] - y["enet"]
y["mgpt_minus_enet"] = y["mgpt"] - y["enet"]
df = f.join(y, how="inner")
df["log_n_window"] = np.log10(df["n_window"])
df["log_dist_best"] = np.log10(df["dist_best"] + 1)
print(len(df), "genes")

GENE = ["expr_mean", "expr_sd", "tn_effect", "purity_r", "n_prom", "prom_island",
        "prom_meth_sd", "log_n_window"]
ASSOC = ["r_prom", "r_near", "r_distal", "n_r03", "log_dist_best"]
FEATS = GENE + ASSOC
OUTS = list(y.columns)

# 1. Spearman
sp = pd.DataFrame({o: [spearmanr(df[c], df[o]).statistic for c in FEATS] for o in OUTS}, index=FEATS)
sp.to_csv(D / "spearman.tsv", sep="\t", float_format="%.3f")
print(sp.round(2).to_string())

# 2. CV R^2 of per-gene R^2 from feature groups
groups = df["chr"].values
cv = GroupKFold(n_splits=5)
rows = []
imp_rows = []
for o in OUTS:
    for name, cols in [("gene", GENE), ("assoc", ASSOC), ("all", FEATS)]:
        X, t = df[cols].values, df[o].values
        pred = np.zeros_like(t)
        for k, (a, b) in enumerate(cv.split(X, t, groups)):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X[a], t[a])
            pred[b] = m.predict(X[b])
            if name == "all":
                pi = permutation_importance(m, X[b], t[b], n_repeats=5, random_state=0, scoring="r2")
                imp_rows += [{"outcome": o, "fold": k, "feature": c, "drop_r2": v}
                             for c, v in zip(cols, pi.importances_mean)]
        r2cv = 1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2)
        rows.append({"outcome": o, "features": name, "cv_r2": r2cv})
cvt = pd.DataFrame(rows).pivot(index="outcome", columns="features", values="cv_r2")[["gene", "assoc", "all"]]
cvt.to_csv(D / "cv_r2.tsv", sep="\t", float_format="%.3f")
print(cvt.round(3).to_string())
imp = pd.DataFrame(imp_rows).groupby(["outcome", "feature"])["drop_r2"].mean().unstack(0)
imp.to_csv(D / "importance.tsv", sep="\t", float_format="%.4f")
print(imp.round(3).to_string())

# 4. bins for figures
bins = []
for c in ["tn_effect", "r_distal", "r_prom", "prom_island", "expr_sd", "log_n_window"]:
    q = pd.qcut(df[c].rank(method="first"), 5, labels=False)
    g = df.groupby(q)
    b = g[OUTS].mean()
    b["feature"], b["bin"], b["lo"], b["hi"] = c, b.index, g[c].min().values, g[c].max().values
    bins.append(b)
pd.concat(bins).to_csv(D / "bins.tsv", sep="\t", index=False, float_format="%.4f")

# simple contrasts for the text
d = df["pc500_minus_enet"]
print("PC500 better by >0.05:", (d > 0.05).sum(), " enet better by >0.05:", (d < -0.05).sum())
for c in FEATS:
    print(f"{c:14s} enet-wins median {df.loc[d < -0.05, c].median():.3g}   pc-wins median {df.loc[d > 0.05, c].median():.3g}")
