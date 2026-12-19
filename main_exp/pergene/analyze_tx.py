"""Which genes do the transformer representations beat the local/PC baselines on?

Outcomes: per-gene test Pearson^2 differences
  mgpt  - enet,  mgpt  - pc500      (MethylGPT factor scores + ridge)
  ft    - enet,  ft    - pc500      (fine-tuned CpGPT2M, linear head)
and, for reference, pc500 - enet.

1. win counts at several margins                                  -> tx_wins.tsv
2. Spearman of each gene feature with each difference             -> tx_spearman.tsv
3. chromosome-grouped CV R^2 of each difference from feature groups -> tx_cv_r2.tsv
4. binned means (distance to best CpG, purity r, tumor-normal effect) -> tx_bins.tsv
5. do the transformers win on the same genes as the PCs?          -> printed
Run: cd main_exp && .venv/bin/python pergene/analyze_tx.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

D = Path(__file__).resolve().parent
ROOT = D.parent

f = pd.read_csv(D / "features.tsv", sep="\t")
f = f[~f["target"].str.contains("__")].set_index("gene")
r2 = pd.read_csv(ROOT / "compare" / "per_gene_r2.tsv", sep="\t").set_index("gene")

MODELS = {
    "enet": "enet",
    "pc500": "all_train_pc500:ridge",
    "mgpt": "mgpt_factors:ridge",
    "ft": "cpgpt2m_ft:linear",
}
missing = [k for k, c in MODELS.items() if c not in r2.columns]
assert not missing, f"missing columns: {missing}"
y = pd.DataFrame({k: r2[c] for k, c in MODELS.items()})

DIFFS = {
    "mgpt_minus_enet": ("mgpt", "enet"),
    "mgpt_minus_pc500": ("mgpt", "pc500"),
    "ft_minus_enet": ("ft", "enet"),
    "ft_minus_pc500": ("ft", "pc500"),
    "pc500_minus_enet": ("pc500", "enet"),
}
for name, (a, b) in DIFFS.items():
    y[name] = y[a] - y[b]

df = f.join(y, how="inner")
df["log_n_window"] = np.log10(df["n_window"])
df["log_dist_best"] = np.log10(df["dist_best"] + 1)
print(len(df), "genes\n")

GENE = ["expr_mean", "expr_sd", "tn_effect", "purity_r", "n_prom", "prom_island",
        "prom_meth_sd", "log_n_window"]
ASSOC = ["r_prom", "r_near", "r_distal", "n_r03", "log_dist_best"]
FEATS = GENE + ASSOC
OUTS = list(DIFFS)

# ---- 1. win counts ----
rows = []
for name, (a, b) in DIFFS.items():
    d = df[name]
    rows.append(dict(diff=name, mean=d.mean(), median=d.median(),
                     wins=(d > 0).sum(), wins_05=(d > 0.05).sum(), wins_10=(d > 0.10).sum(),
                     losses_05=(d < -0.05).sum(), losses_10=(d < -0.10).sum()))
w = pd.DataFrame(rows)
w.to_csv(D / "tx_wins.tsv", sep="\t", index=False, float_format="%.4f")
print(w.to_string(index=False), "\n")

# ---- 2. Spearman ----
sp = pd.DataFrame({o: [spearmanr(df[c], df[o]).statistic for c in FEATS] for o in OUTS}, index=FEATS)
sp.to_csv(D / "tx_spearman.tsv", sep="\t", float_format="%.3f")
print(sp.round(2).to_string(), "\n")

# ---- 3. CV R^2 from feature groups ----
groups = df["chr"].values
cv = GroupKFold(n_splits=5)
rows = []
for o in OUTS:
    for gname, cols in [("gene", GENE), ("assoc", ASSOC), ("all", FEATS)]:
        X, t = df[cols].values, df[o].values
        pred = np.zeros_like(t)
        for a, b in cv.split(X, t, groups):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              random_state=0).fit(X[a], t[a])
            pred[b] = m.predict(X[b])
        ss = 1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        rows.append(dict(outcome=o, features=gname, cv_r2=ss))
c = pd.DataFrame(rows).pivot(index="outcome", columns="features", values="cv_r2")
c.to_csv(D / "tx_cv_r2.tsv", sep="\t", float_format="%.3f")
print(c.round(3).to_string(), "\n")

# ---- 4. binned means ----
bins = []
dist_edges = [0, 1e4, 1e5, 1e6, 3e6, 1e7 + 1]
dist_lab = ["<10 kb", "10-100 kb", "0.1-1 Mb", "1-3 Mb", "3-10 Mb"]
df["dist_bin"] = pd.cut(df["dist_best"], dist_edges, labels=dist_lab, include_lowest=True)
for o in OUTS:
    g = df.groupby("dist_bin", observed=True)[o].agg(["mean", "size"])
    for lab, r in g.iterrows():
        bins.append(dict(outcome=o, var="dist_best", bin=lab, mean=r["mean"], n=int(r["size"])))
for var in ["purity_r", "tn_effect", "expr_sd"]:
    q = pd.qcut(df[var], 5, labels=[f"Q{i}" for i in range(1, 6)])
    for o in OUTS:
        g = df.groupby(q, observed=True)[o].agg(["mean", "size"])
        for lab, r in g.iterrows():
            bins.append(dict(outcome=o, var=var, bin=lab, mean=r["mean"], n=int(r["size"])))
b = pd.DataFrame(bins)
b.to_csv(D / "tx_bins.tsv", sep="\t", index=False, float_format="%.4f")
for var in ["dist_best", "purity_r", "tn_effect"]:
    print(b[b["var"] == var].pivot(index="bin", columns="outcome", values="mean").round(3).to_string(), "\n")

# ---- 5. same genes as the PCs? ----
print("Spearman between model-vs-enet differences:")
for a, bb in [("mgpt_minus_enet", "pc500_minus_enet"), ("ft_minus_enet", "pc500_minus_enet"),
              ("mgpt_minus_enet", "ft_minus_enet")]:
    print(f"  {a:20s} vs {bb:20s} {spearmanr(df[a], df[bb]).statistic:+.3f}")

print("\nGenes where a transformer beats BOTH baselines by >0.05:")
for m in ["mgpt", "ft"]:
    sel = (df[f"{m}_minus_enet"] > 0.05) & (df[f"{m}_minus_pc500"] > 0.05)
    print(f"  {m}: {sel.sum()} genes")
    if sel.sum():
        sub = df[sel]
        print("    feature medians vs rest (median_sel / median_rest):")
        for c in ["purity_r", "tn_effect", "expr_sd", "log_dist_best", "r_near", "r_distal"]:
            print(f"      {c:14s} {sub[c].median():+.3f} / {df[~sel][c].median():+.3f}")
        print("    top 15 by margin over enet:",
              ", ".join(sub.sort_values(f"{m}_minus_enet", ascending=False).head(15).index))
