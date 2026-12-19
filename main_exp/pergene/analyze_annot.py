"""Annotation-based cuts of per-gene performance: what do local/linear models predict well,
what do the pretrained transformer models predict well, and what does that suggest biologically?

Uses only annotations already in the repo (no downloads):
  - promoter CpG-island context (Island / Shore / Shelf / OpenSea) from pergene/promoter_probes.tsv
  - chromosome (autosome vs chrX)
  - number of annotated promoters per gene (n_prom)
  - expression level and variability (expr_mean, expr_sd, and CV-like sd/mean)
  - local probe density in the +-10 Mb window (n_window) = gene-dense vs gene-poor neighbourhood
  - tumour-vs-normal effect and purity correlation (expression-side biology)

Models: enet and pc500 (linear baselines), mgpt and ft (pretrained), plus their differences.
Writes pergene/annot_<cut>.tsv and prints each table.
Run: cd main_exp && .venv/bin/python pergene/analyze_annot.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
ROOT = D.parent

f = pd.read_csv(D / "features.tsv", sep="\t")
f = f[~f["target"].str.contains("__")].set_index("gene")
r2 = pd.read_csv(ROOT / "compare" / "per_gene_r2.tsv", sep="\t").set_index("gene")

MODELS = {"enet": "enet", "pc500": "all_train_pc500:ridge",
          "mgpt": "mgpt_factors:ridge", "ft": "cpgpt2m_ft:linear"}
y = pd.DataFrame({k: r2[c] for k, c in MODELS.items()})
y["mgpt_minus_enet"] = y["mgpt"] - y["enet"]
y["ft_minus_enet"] = y["ft"] - y["enet"]
y["pc500_minus_enet"] = y["pc500"] - y["enet"]
df = f.join(y, how="inner")
SHOW = ["enet", "pc500", "mgpt", "ft", "pc500_minus_enet", "mgpt_minus_enet", "ft_minus_enet"]


def table(name, key, order=None):
    g = df.groupby(key, observed=True)
    out = g[SHOW].mean()
    out.insert(0, "n_genes", g.size())
    if order is not None:
        out = out.reindex([o for o in order if o in out.index])
    out.to_csv(D / f"annot_{name}.tsv", sep="\t", float_format="%.4f")
    print(f"\n=== {name} ===")
    print(out.round(3).to_string())
    return out


# ---- 1. promoter CpG-island context (dominant class among a gene's promoter probes) ----
pp = pd.read_csv(D / "promoter_probes.tsv", sep="\t")
grp = {"Island": "Island", "N_Shore": "Shore", "S_Shore": "Shore",
       "N_Shelf": "Shelf", "S_Shelf": "Shelf", "OpenSea": "OpenSea"}
pp["cls"] = pp["relation_to_island"].map(grp)
dom = (pp.groupby(["gene", "cls"]).size().rename("n").reset_index()
       .sort_values(["gene", "n"], ascending=[True, False])
       .drop_duplicates("gene").set_index("gene")["cls"])
df["island_ctx"] = dom.reindex(df.index)
table("island_context", "island_ctx", ["Island", "Shore", "Shelf", "OpenSea"])

# ---- 2. chromosome: autosome vs chrX ----
df["chrom_class"] = np.where(df["chr"] == "chrX", "chrX", "autosome")
table("chromosome", "chrom_class", ["autosome", "chrX"])

# ---- 3. expression level x variability: housekeeping-like vs variable ----
hi_mean = df["expr_mean"] > df["expr_mean"].median()
hi_sd = df["expr_sd"] > df["expr_sd"].median()
df["expr_class"] = np.select(
    [hi_mean & ~hi_sd, hi_mean & hi_sd, ~hi_mean & ~hi_sd, ~hi_mean & hi_sd],
    ["high expr, stable", "high expr, variable", "low expr, stable", "low expr, variable"], default="")
table("expression_class", "expr_class",
      ["high expr, stable", "high expr, variable", "low expr, stable", "low expr, variable"])

# ---- 4. promoter count ----
df["n_prom_class"] = pd.cut(df["n_prom"], [0, 1, 2, 4, 1e9],
                            labels=["1", "2", "3-4", "5+"])
table("promoter_count", "n_prom_class", ["1", "2", "3-4", "5+"])

# ---- 5. local probe density in the window (gene-dense vs gene-poor neighbourhood) ----
df["density_q"] = pd.qcut(df["n_window"], 4, labels=["Q1 sparse", "Q2", "Q3", "Q4 dense"])
table("window_density", "density_q")

# ---- 6. tumour-vs-normal effect quartiles (expression-side biology) ----
df["tn_q"] = pd.qcut(df["tn_effect"], 4, labels=["Q1 weak", "Q2", "Q3", "Q4 strong"])
table("tumor_normal_effect", "tn_q")

# ---- 7. purity correlation quartiles ----
df["pur_q"] = pd.qcut(df["purity_r"], 4, labels=["Q1 weak", "Q2", "Q3", "Q4 strong"])
table("purity_corr", "pur_q")

# ---- 8. joint: island context x where the best CpG sits ----
df["near"] = np.where(df["dist_best"] < 1e5, "best CpG <100 kb", "best CpG >100 kb")
j = df.groupby(["island_ctx", "near"], observed=True)[
    ["enet", "pc500", "mgpt", "mgpt_minus_enet"]].mean()
j.insert(0, "n_genes", df.groupby(["island_ctx", "near"], observed=True).size())
j.to_csv(D / "annot_island_x_distance.tsv", sep="\t", float_format="%.4f")
print("\n=== island context x distance to best CpG ===")
print(j.round(3).to_string())
print("\nwrote pergene/annot_*.tsv")
