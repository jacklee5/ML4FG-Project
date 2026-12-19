"""Figures for the final report. Reads results tables only; re-run after new results land.
Run: main_exp/.venv/bin/python report/make_figs.py   (from the repo root)
Outputs: report/figs/*.pdf (vector) and *.png (for slides)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

R = Path(__file__).resolve().parents[1]
OUT = R / "report" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# reference palette (light), fixed order by model family
C = {"local": "#257de0", "pc": "#f47230", "mgpt": "#00b894", "cpgpt": "#6a4ce2", "other": "#8c8c8c"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "sans-serif",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


# ---------------------------------------------------------------- Fig 1: overview cartoon
def fig_overview():
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.set_xlim(-1.5, 101.5); ax.set_ylim(0, 36); ax.axis("off")

    def box(x, y, w, h, text, col, fs=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=col + "22", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))

    box(0, 13, 17, 10, "TCGA-BRCA\n873 samples\n450K methylation\n395,505 CpGs", C["other"], 7.5)
    ax.text(8.5, 7.5, "split by patient\ntrain 612 / val 87 / test 174", ha="center", fontsize=6.8, color=INK2)
    rows = [
        (29, "Local: elastic net on CpGs\nwithin ±10 Mb (geneEXPLORE)\nDeepMethyGene CNN (100 genes)", C["local"]),
        (20, "Global: top-k PCA of all CpGs\n(k = 10–500, fit on train)", C["pc"]),
        (11, "MethylGPT (frozen)\n2,048-d sample embedding", C["mgpt"]),
        (2, "CpGPT: frozen 100M / 2M embedding\nor 2M fine-tuned end-to-end", C["cpgpt"]),
    ]
    for y, t, col in rows:
        box(24, y, 34, 7, t, col, 7)
        arrow(17.6, 18, 23.4, y + 3.5)
        arrow(58.6, y + 3.5, 63.4, 18)
    box(64, 13, 16, 10, "ridge / MLP /\nlinear head\n(penalty on val)", C["other"], 7.5)
    arrow(80.6, 18, 83.4, 18)
    box(84, 13, 16, 10, "expression of\n13,982 genes\ntest $R^2$ per gene", C["other"], 7.5)
    ax.text(92.5, 7.5, "which gene features\nexplain $R^2$?", ha="center", fontsize=6.8, color=INK2)
    save(fig, "fig1_overview")


# ---------------------------------------------------------------- Fig 2: all-gene comparison
MODELS = [  # key in compare tables, label, family
    ("enet", "Elastic net, ±10 Mb (geneEXPLORE)", "local"),
    ("all_train_pc500:ridge", "500 PCs + ridge", "pc"),
    ("all_train_pc50:ridge", "50 PCs + ridge", "pc"),
    ("all_train_pc10:ridge", "10 PCs + ridge", "pc"),
    ("mgpt_factors:ridge", "MethylGPT factors + ridge", "mgpt"),
    ("mgpt_encoder:mlp", "MethylGPT encoder + MLP", "mgpt"),
    ("cpgpt2m_ft:linear", "CpGPT2M fine-tuned", "cpgpt"),
    ("cpgpt2m_frozen:mlp", "CpGPT2M frozen + MLP", "cpgpt"),
    ("cpgpt100m:mlp", "CpGPT100M frozen + MLP", "cpgpt"),
]


def fig_main():
    s = pd.read_csv(R / "main_exp/compare/summary.tsv", sep="\t").set_index("model")
    sp = pd.read_csv(R / "main_exp/compare/summary_pur.tsv", sep="\t").set_index("model")
    m = [x for x in MODELS if x[0] in s.index]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 0.32 * len(m) + 0.9), sharey=True,
                            gridspec_kw={"wspace": 0.08})
    y = np.arange(len(m))[::-1]
    for ax, tab, title in [(axs[0], s, "All 174 test samples"), (axs[1], sp, "157 test tumors (purity known)")]:
        v = [tab.loc[k, "mean"] if k in tab.index else np.nan for k, _, _ in m]
        ax.barh(y, v, height=0.62, color=[C[f] for _, _, f in m], edgecolor="white", linewidth=2)
        for yi, vi in zip(y, v):
            if np.isfinite(vi):
                ax.text(vi + 0.006, yi, f"{vi:.3f}", va="center", fontsize=7.5, color=INK)
        ax.axvline(tab.loc["enet", "mean"], color=C["local"], lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(0, 0.52); ax.set_title(title, color=INK)
        ax.set_xlabel("mean test $R^2$ over 13,982 genes")
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(y, [l for _, l, _ in m])
    save(fig, "fig2_main")


# ---------------------------------------------------------------- Fig 3: DeepMethyGene fair comparison
def fig_dmg():
    s = pd.read_csv(R / "fair_compare/summary.tsv", sep="\t").set_index("model")
    g = pd.read_csv(R / "fair_compare/per_gene_r2.tsv", sep="\t")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.45})
    ms = [("enet_valselect", "Elastic net", "local"), ("pc200", "200 PCs + ridge", "pc"),
          ("DMG_A", "DeepMethyGene A", "other"), ("DMG_B", "DeepMethyGene B", "other"),
          ("pc10", "10 PCs + ridge", "pc"), ("purity", "Purity only", "other")]
    y = np.arange(len(ms))[::-1]
    v = [s.loc[k, "mean_R2"] for k, _, _ in ms]
    ax = axs[0]
    ax.barh(y, v, height=0.62, color=[C[f] for _, _, f in ms], edgecolor="white", linewidth=2)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.008, yi, f"{vi:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y, [l for _, l, _ in ms]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.55); ax.set_xlabel("mean test $R^2$ (100 genes, 174 samples)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); panel(ax, "a")
    ax = axs[1]
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.scatter(g["DMG_B"], g["enet_valselect"], s=14, color=C["local"], edgecolor="white", lw=0.5)
    w = int((g["enet_valselect"] > g["DMG_B"]).sum())
    ax.text(0.04, 0.93, f"elastic net better: {w}/100", transform=ax.transAxes, fontsize=7.5)
    ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9); ax.set_aspect("equal")
    ax.set_xlabel("DeepMethyGene B $R^2$"); ax.set_ylabel("elastic net $R^2$"); panel(ax, "b")
    save(fig, "fig3_dmg")


# ---------------------------------------------------------------- Fig 4: per-gene analysis
def fig_pergene():
    D = R / "main_exp/pergene"
    f = pd.read_csv(D / "features.tsv", sep="\t")
    f = f[~f["target"].str.contains("__")].set_index("gene")
    r2 = pd.read_csv(R / "main_exp/compare/per_gene_r2.tsv", sep="\t").set_index("gene")
    df = f.join(pd.DataFrame({"enet": r2["enet"], "pc": r2["all_train_pc500:ridge"]}), how="inner")
    df["d"] = df["pc"] - df["enet"]
    cv = pd.read_csv(D / "cv_r2.tsv", sep="\t").set_index("outcome")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.6})
    ax = axs[0]
    hb = ax.hexbin(df["enet"], df["pc"], gridsize=40, cmap="Blues", mincnt=1, bins="log", linewidths=0)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("elastic net $R^2$"); ax.set_ylabel("500 PCs + ridge $R^2$")
    ax.text(-0.3, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

    ax = axs[1]
    edges = [0, 1e4, 1e5, 1e6, 3e6, 1e7 + 1]
    labs = ["<10 kb", "10–100 kb", "0.1–1 Mb", "1–3 Mb", "3–10 Mb"]
    b = pd.cut(df["dist_best"], edges, right=False, labels=labs)
    g = df.groupby(b, observed=True)["d"]
    mu, se, n = g.mean(), g.std() / np.sqrt(g.size()), g.size()
    x = np.arange(len(labs))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(x, mu.values, yerr=1.96 * se.values, fmt="o-", color=C["pc"], ms=4, lw=1.5, capsize=2)
    ax.set_xticks(x, labs, rotation=35, ha="right")
    ax.set_xlabel("distance from TSS to the CpG most\ncorrelated with expression (train)")
    ax.set_ylabel("mean $R^2$: PCs − elastic net")
    print("fig4b bin sizes:", dict(n))
    panel(ax, "b")

    ax = axs[2]
    outs = [("enet", "elastic net $R^2$"), ("pc500", "PC $R^2$"), ("pc500_minus_enet", "PC − enet")]
    grp = [("gene", "gene properties", "#9ec5f2"), ("assoc", "CpG–expression r", C["local"]),
           ("all", "both", "#13447f")]
    w = 0.26
    for j, (k, lab, col) in enumerate(grp):
        ax.bar(np.arange(3) + (j - 1) * w, [cv.loc[o, k] for o, _ in outs], width=w, color=col,
               edgecolor="white", lw=1, label=lab)
    ax.set_xticks(np.arange(3), [l for _, l in outs], rotation=20, ha="right")
    ax.set_ylabel("variance explained\n(held-out chromosomes)"); ax.set_ylim(0, 0.7)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); panel(ax, "c")
    save(fig, "fig4_pergene")


if __name__ == "__main__":
    fig_overview(); fig_main(); fig_dmg(); fig_pergene()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


# ---------------------------------------------------------------- slide-only figure: Fig 4b, larger type
def fig_slide_distance():
    D = R / "main_exp/pergene"
    f = pd.read_csv(D / "features.tsv", sep="\t")
    f = f[~f["target"].str.contains("__")].set_index("gene")
    r2 = pd.read_csv(R / "main_exp/compare/per_gene_r2.tsv", sep="\t").set_index("gene")
    df = f.join((r2["all_train_pc500:ridge"] - r2["enet"]).rename("d"), how="inner")
    edges = [0, 1e4, 1e5, 1e6, 3e6, 1e7 + 1]
    labs = ["<10 kb", "10–100 kb", "0.1–1 Mb", "1–3 Mb", "3–10 Mb"]
    g = df.groupby(pd.cut(df["dist_best"], edges, right=False, labels=labs), observed=True)["d"]
    mu, se = g.mean(), g.std() / np.sqrt(g.size())
    with plt.rc_context({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13}):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        x = np.arange(len(labs))
        ax.axhline(0, color=INK2, lw=1)
        ax.errorbar(x, mu.values, yerr=1.96 * se.values, fmt="o-", color=C["pc"], ms=7, lw=2.5, capsize=3)
        ax.set_xticks(x, labs)
        ax.set_xlabel("distance from gene to its most expression-correlated CpG")
        ax.set_ylabel("$R^2$: global PCs − local model")
        ax.text(2.6, 0.03, "global better", ha="center", color=C["pc"], fontsize=13)
        ax.text(0.15, -0.066, "local better", ha="left", color=C["local"], fontsize=13)
        save(fig, "slide_distance")


fig_slide_distance()


# ---------------------------------------------------------------- Fig 5: ensemble with geneEXPLORE
def fig_ensemble():
    cur = pd.read_csv(R / "main_exp/compare/ensemble_curve.tsv", sep="\t")
    pg = pd.read_csv(R / "main_exp/compare/ensemble_per_gene.tsv", sep="\t")
    series = [("pc500", "500 PCs + ridge", C["pc"]),
              ("mgpt", "MethylGPT factors", C["mgpt"]),
              ("ft", "CpGPT2M fine-tuned", C["cpgpt"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # (a) blend-weight curve
    ax = axes[0]
    enet = cur[(cur.other == "pc500") & (cur.w == 0)].test_mean_r2.iloc[0]
    ax.axhline(enet, color=C["local"], ls="--", lw=1.2, zorder=1)
    ax.text(0.99, enet + 0.005, "elastic net alone", color=C["local"], fontsize=7.5,
            va="bottom", ha="right")
    for k, lab, col in series:
        g = cur[cur.other == k].sort_values("w")
        ax.plot(g.w, g.test_mean_r2, "-", color=col, lw=2, label=lab, zorder=2)
        i = g.val_mse.idxmin()
        ax.plot(g.loc[i, "w"], g.loc[i, "test_mean_r2"], "o", color=col, ms=6,
                mec="white", mew=1.2, zorder=3)
    ax.set_xlabel("weight on the second model")
    ax.set_ylabel("mean test $R^2$")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    ax.set_title("blend with the local elastic net", fontsize=8.5, color=INK2)
    panel(ax, "a")

    # (b) per-gene scatter: enet vs best blend
    ax = axes[1]
    x, y = pg["enet"].values, pg["pc500_blend_global"].values
    ax.hexbin(x, y, gridsize=55, bins="log", cmap="Blues", mincnt=1, linewidths=0)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("per-gene $R^2$, elastic net")
    ax.set_ylabel("per-gene $R^2$, elastic net + PCs")
    won = int((y > x).sum())
    ax.text(0.04, 0.95, f"blend better on\n{won:,} of {len(x):,} genes", fontsize=7.5,
            color=INK, va="top")
    ax.set_title("validation-selected blend ($w$ = 0.45)", fontsize=8.5, color=INK2)
    panel(ax, "b")

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5_ensemble")
    print("fig5: enet", round(enet, 4), "blend", round(y.mean(), 4), "won", won)


fig_ensemble()
