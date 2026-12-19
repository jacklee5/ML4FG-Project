"""Figures comparing the transformer representations with the linear baselines.
Reads result tables only. Run from the repo root:
  main_exp/.venv/bin/python report/make_figs_transformer.py
Writes report/figs/fig2_main (remade: MethylGPT full embedding + ridge only), fig8_pergene_scatter,
fig9_distance, fig10_chrx (.pdf + .png)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "report"))
import make_figs as mf  # noqa: E402  (reuses palette, rcParams, save, panel and the fig2 code)

C, INK, INK2, GRID, save, panel = mf.C, mf.INK, mf.INK2, mf.GRID, mf.save, mf.panel

ENET, PC, MG, FT = "enet", "all_train_pc500:ridge", "mgpt_final:ridge", "cpgpt2m_ft:linear"
MG_LABEL = "MethylGPT full embedding"


def load():
    r2 = pd.read_csv(R / "main_exp/compare/per_gene_r2.tsv", sep="\t").set_index("gene")
    f = pd.read_csv(R / "main_exp/pergene/features.tsv", sep="\t")
    f = f[~f["target"].str.contains("__")].set_index("gene")
    return r2, f


# ------------------------------------------------------------ Fig 2 remade
def fig2():
    mf.MODELS[:] = [m for m in mf.MODELS if m[0] not in ("mgpt_factors:ridge", "mgpt_encoder:mlp")]
    mf.MODELS.insert(4, (MG, "MethylGPT full embedding + ridge", "mgpt"))
    mf.fig_main()


# ------------------------------------------------------------ Fig 8: per-gene transformer vs PCs
def fig_scatter(r2):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5), gridspec_kw={"wspace": 0.3})
    out = {}
    for ax, (k, lab, col, tag) in zip(axs, [(MG, MG_LABEL + " + ridge", C["mgpt"], "a"),
                                            (FT, "CpGPT2M fine-tuned", C["cpgpt"], "b")]):
        x, y, e = r2[PC].values, r2[k].values, r2[ENET].values
        ax.hexbin(x, y, gridsize=45, bins="log", cmap="Greys", mincnt=1, linewidths=0)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 2)))
        both = (y - np.maximum(x, e)) > 0.05   # beats both linear baselines by > 0.05
        ax.scatter(x[both], y[both], s=14, color=col, edgecolor="white", lw=0.5, zorder=3)
        rho = spearmanr(y - e, x - e)[0]
        out[tag] = (int(both.sum()), int((y > x).sum()), rho)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("500 PCs + ridge, per-gene test $R^2$")
        ax.set_ylabel(f"{lab}\nper-gene test $R^2$", color=INK)
        panel(ax, tag)
    save(fig, "fig8_pergene_scatter")
    return out


# ------------------------------------------------------------ Fig 9: distance to the best CpG
def fig_distance(r2, f):
    df = f[["dist_best"]].join(r2[[ENET, PC, MG, FT]], how="inner")
    edges = [0, 1e4, 1e5, 1e6, 3e6, 1e7 + 1]
    labs = ["<10 kb", "10–100 kb", "0.1–1 Mb", "1–3 Mb", "3–10 Mb"]
    df["bin"] = pd.cut(df["dist_best"], edges, right=False, labels=labs)
    n = df.groupby("bin", observed=True).size()
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(labs))
    tab = {}
    for k, lab, col, mk, dx in [(ENET, "Elastic net", C["local"], "D", -0.09),
                                (PC, "500 PCs + ridge", C["pc"], "o", -0.03),
                                (MG, MG_LABEL + " + ridge", C["mgpt"], "s", 0.03),
                                (FT, "CpGPT2M fine-tuned", C["cpgpt"], "^", 0.09)]:
        d = df[k].groupby(df["bin"], observed=True)
        mu, se = d.mean(), d.std() / np.sqrt(d.size())
        tab[lab] = mu.round(3).tolist()
        ax.errorbar(x + dx, mu.values, yerr=1.96 * se.values, fmt=mk + "-", color=col, ms=5, lw=1.6,
                    capsize=2, label=lab)
    ax.set_xticks(x, [f"{l}\n(n={v:,})" for l, v in zip(labs, n)])
    ax.set_xlabel("distance from the TSS to the CpG most correlated with expression (train)")
    ax.set_ylabel("mean test $R^2$")
    ax.set_ylim(0, 0.62)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig9_distance")
    return tab


# ------------------------------------------------------------ Fig 10: chrX vs autosomes
def fig_chrx(r2, f):
    df = f[["chr"]].join(r2[[ENET, MG, FT]], how="inner")
    df["cls"] = np.where(df["chr"] == "chrX", "chrX", "autosomes")
    g = df.groupby("cls")[[ENET, MG, FT]].mean()
    n = df.groupby("cls").size()
    ms = [(ENET, "Elastic net", C["local"]), (MG, "MethylGPT full", C["mgpt"]), (FT, "CpGPT2M fine-tuned", C["cpgpt"])]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    w, x = 0.24, np.arange(2)
    cls = ["autosomes", "chrX"]
    for j, (k, lab, col) in enumerate(ms):
        v = [g.loc[c, k] for c in cls]
        ax.bar(x + (j - 1) * w, v, width=w, color=col, edgecolor="white", lw=1.5, label=lab)
        for xi, vi in zip(x + (j - 1) * w, v):
            ax.text(xi, vi + 0.008, f"{vi:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [f"{c}\n(n={n[c]:,} genes)" for c in cls])
    ax.set_ylabel("mean test $R^2$"); ax.set_ylim(0, 0.52)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig10_chrx")
    return g.round(3)


if __name__ == "__main__":
    r2, f = load()
    fig2()
    print("scatter (n beats both, n above diag, rho):", fig_scatter(r2))
    print("distance bin means:", fig_distance(r2, f))
    print(fig_chrx(r2, f))
