"""Combine all models on the same 174 test samples (folds 9-10) for the 100 DMG genes.

Inputs: DeepMethyGene/cloud_results/dmg_bf16{.tsv,.preds.tsv} (DMG variants A and B),
fair_compare/out/enet_* (enet_fixed_split.R), fair_compare/out/baseline_* (baselines.py).
All R^2 are recomputed from per-sample test predictions (squared Pearson r, 0 if constant), on
  - the full test set (174), and
  - the tumor-with-purity subset (test primary tumors with a CPE score), suffix "_sub".
The purity baseline exists only on the subset; its full-test column holds the subset value.
Wilcoxon signed-rank (scipy, two-sided) per model vs enet_valselect and vs DMG_B.

Usage (from repo root): DeepMethyGene/.venv/bin/python fair_compare/summarize.py
Writes fair_compare/per_gene_r2.tsv, summary.tsv, summary_subset.tsv, sanity_check.tsv
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = "fair_compare/out"
MODELS = ["DMG_A", "DMG_B", "enet_valselect", "enet_cv18", "purity", "pc10", "pc50", "pc200"]


def r2(p, y):
    if np.std(p) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(p, y)[0, 1] ** 2)


dmg = pd.read_csv("DeepMethyGene/cloud_results/dmg_bf16.tsv", sep="\t")
genes = list(dict.fromkeys(dmg.gene))
dp = pd.read_csv("DeepMethyGene/cloud_results/dmg_bf16.preds.tsv", sep="\t")
dp["model"] = "DMG_" + dp.variant
preds = pd.concat([dp[["gene", "model", "sample.id", "y", "pred"]],
                   pd.read_csv(f"{OUT}/enet_preds.tsv", sep="\t"),
                   pd.read_csv(f"{OUT}/baseline_preds.tsv", sep="\t")])
sub_ids = set(preds.loc[preds.model == "purity", "sample.id"])
test_ids = set(dp["sample.id"])
assert len(test_ids) == 174 and sub_ids <= test_ids
for m in MODELS:  # every model scored on exactly the same samples
    ids = preds[preds.model == m].groupby("gene")["sample.id"].apply(frozenset)
    assert len(ids) == 100 and all(s == (sub_ids if m == "purity" else test_ids) for s in ids), m

# y consistency across sources
yy = preds.pivot_table(index=["gene", "sample.id"], columns="model", values="y")
y_maxdiff = float((yy.max(axis=1) - yy.min(axis=1)).max())

rows = []
for g in genes:
    row = {"gene": g, "n_probes": int(dmg.loc[dmg.gene == g, "n_probes"].iloc[0])}
    for m in MODELS:
        d = preds[(preds.gene == g) & (preds.model == m)]
        row[m] = r2(d.pred.values, d.y.values)
        ds = d[d["sample.id"].isin(sub_ids)]
        row[m + "_sub"] = r2(ds.pred.values, ds.y.values)
    rows.append(row)
tab = pd.DataFrame(rows)

# recomputed DMG R^2 must equal what train.py reported
chk = dmg.pivot(index="gene", columns="variant", values="r2_test").reindex(genes)
dmg_diff = max(abs(chk.A.values - tab.DMG_A.values).max(), abs(chk.B.values - tab.DMG_B.values).max())
# enet R^2 must equal what the R script reported
er = pd.read_csv(f"{OUT}/enet_r2.tsv", sep="\t").set_index("gene").reindex(genes)
enet_diff = max(abs(er.enet_valselect.values - tab.enet_valselect.values).max(),
                abs(er.enet_cv18.values - tab.enet_cv18.values).max())
tab.to_csv("fair_compare/per_gene_r2.tsv", sep="\t", index=False, float_format="%.4f")


def summarize(suffix):
    out = []
    for m in MODELS:
        v = tab[m + suffix].values
        r = {"model": m, "mean_R2": v.mean(), "median_R2": np.median(v)}
        for ref in ("enet_valselect", "DMG_B"):
            w = tab[ref + suffix].values
            d = v - w
            r[f"wins_vs_{ref}"] = int((d > 0).sum())
            r[f"meandiff_vs_{ref}"] = d.mean()
            r[f"wilcoxon_p_vs_{ref}"] = np.nan if m == ref else wilcoxon(v, w).pvalue
        out.append(r)
    return pd.DataFrame(out)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
s_full, s_sub = summarize(""), summarize("_sub")
s_full.to_csv("fair_compare/summary.tsv", sep="\t", index=False, float_format="%.4g")
s_sub.to_csv("fair_compare/summary_subset.tsv", sep="\t", index=False, float_format="%.4g")
print(f"test n = {len(test_ids)}; tumor-with-purity test subset n = {len(sub_ids)}")
print(f"max |y| disagreement across sources {y_maxdiff:.2e}; DMG R2 recompute diff {dmg_diff:.1e}; "
      f"enet R2 recompute diff {enet_diff:.1e}")
print("\n== full test set (purity row = its subset value) ==")
print(s_full.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
print("\n== tumor-with-purity test subset ==")
print(s_sub.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# sanity check vs geneEXPLORE's original 10-fold CV R^2 on all 873 samples
ge = pd.read_csv("geneEXPLORER/purity_baseline_R2_per_gene.csv").set_index("gene")
sc = tab[["gene", "enet_valselect", "enet_cv18"]].copy()
sc["geneEXPLORE_cv10"] = ge.reindex(sc.gene)["enet_R2_random_873samples"].values
sc["diff_valselect_minus_cv10"] = sc.enet_valselect - sc.geneEXPLORE_cv10
sc.to_csv("fair_compare/sanity_check.tsv", sep="\t", index=False, float_format="%.4f")
ok = sc.dropna()
print(f"\n== sanity: {len(ok)}/{len(sc)} genes in geneEXPLORE CV table ==")
print(f"mean R2: geneEXPLORE 10-fold CV {ok.geneEXPLORE_cv10.mean():.4f}, enet_valselect {ok.enet_valselect.mean():.4f}, "
      f"enet_cv18 {ok.enet_cv18.mean():.4f}")
print(f"mean diff valselect - cv10 {ok.diff_valselect_minus_cv10.mean():.4f}; "
      f"Pearson r across genes {np.corrcoef(ok.enet_valselect, ok.geneEXPLORE_cv10)[0, 1]:.3f} (valselect), "
      f"{np.corrcoef(ok.enet_cv18, ok.geneEXPLORE_cv10)[0, 1]:.3f} (cv18); "
      f"wilcoxon p {wilcoxon(ok.enet_valselect, ok.geneEXPLORE_cv10).pvalue:.3g}")
