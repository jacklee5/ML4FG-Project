"""Step 1 of the CpG input selection for CpGPT2M fine-tuning (runs on the laptop).

(1) Window union: probes (hg19 positions, data/probes.csv) within +-10 Mb of the promoter of any of
    the 13,982 genes (data/genes.csv). Promoters = geneEXPLORER/hg19_promoter.txt rows whose gene name is
    in the list (all rows of a gene, as geneEXPLORE does); window = [start - 1e7, end + 1e7] on the same
    chromosome (geneEXPLORE's enhancer.range = 1e7, closed GRanges overlap).
(2) Variance of BETA values (cpgpt/input/beta.npy, raw Xena 450K betas, NaN = missing -> nanvar) over
    TRAIN samples only (split == "train", folds 1-7). Probes with < 50% non-missing train values are dropped.
Output: cpgpt_ft/cpg_candidates.tsv = window-union probes ranked by train variance (top 30,000 kept,
    enough to take the top 5,000 after the CpGPT vocab/DNA-embedding filter on the VM).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
samples = pd.read_csv(ROOT / "data" / "samples.csv")
genes = set(pd.read_csv(ROOT / "data" / "genes.csv")["gene"].astype(str))
prom = pd.read_csv(ROOT.parent / "geneEXPLORER" / "hg19_promoter.txt", sep="\t")
prom.columns = ["chr", "start", "end", "gene", "strand"]
pm = prom[prom.gene.isin(genes)]
info = dict(n_genes=len(genes), n_genes_with_promoter=int(pm.gene.nunique()), n_promoter_rows=len(pm))
missing = sorted(genes - set(pm.gene))
info["genes_without_promoter_row"] = missing[:20]
probes = pd.read_csv(ROOT / "data" / "probes.csv")
inwin = np.zeros(len(probes), bool)
for c, g in pm.groupby("chr"):
    m = (probes.chr == c).values
    pos = probes.pos.values[m]
    lo, hi = (g.start - 1e7).values, (g.end + 1e7).values
    # union of intervals -> merge
    o = np.argsort(lo); lo, hi = lo[o], hi[o]
    hit = np.zeros(m.sum(), bool)
    cur_lo, cur_hi = lo[0], hi[0]
    ivs = []
    for a, b in zip(lo[1:], hi[1:]):
        if a <= cur_hi:
            cur_hi = max(cur_hi, b)
        else:
            ivs.append((cur_lo, cur_hi)); cur_lo, cur_hi = a, b
    ivs.append((cur_lo, cur_hi))
    for a, b in ivs:
        hit |= (pos >= a) & (pos <= b)
    inwin[np.flatnonzero(m)] = hit
info["n_probes_hg19_positions"] = len(probes)
info["n_probes_window_union"] = int(inwin.sum())
win = probes[inwin].reset_index(drop=True)

# beta matrix (samples.txt order must equal samples.csv order)
INP = ROOT / "cpgpt" / "input"
assert (INP / "samples.txt").read_text().split() == list(samples["sample.id"].astype(str))
bprobes = np.array((INP / "probes.txt").read_text().split())
X = np.load(INP / "beta.npy", mmap_mode="r")
col = pd.Series(np.arange(len(bprobes)), index=bprobes)
win = win[win.probe.isin(col.index)].reset_index(drop=True)
info["n_window_union_in_beta_matrix"] = len(win)
tr = np.flatnonzero(samples.split.values == "train")
info["n_train"] = len(tr)
cols = col[win.probe].values
order = np.argsort(cols)
Xt = np.asarray(X[tr][:, cols[order]], dtype=np.float64)
nn = np.isfinite(Xt).sum(0)
var = np.full(len(cols), np.nan)
ok = nn >= 0.5 * len(tr)
var_o = np.where(ok, np.nanvar(Xt, axis=0, ddof=1), np.nan)
var[order] = var_o
nnr = np.empty(len(cols), int); nnr[order] = nn
win["train_var_beta"] = var
win["train_n_nonmissing"] = nnr
info["n_dropped_lt50pct_nonmissing"] = int((~np.isfinite(var)).sum())
win = win[np.isfinite(win.train_var_beta)].sort_values("train_var_beta", ascending=False, kind="stable")
win.head(30000)[["probe", "chr", "pos", "train_var_beta", "train_n_nonmissing"]].to_csv(
    HERE / "cpg_candidates.tsv", sep="\t", index=False, float_format="%.6g")
info["var_rank1"] = float(win.train_var_beta.iloc[0]); info["var_rank5000"] = float(win.train_var_beta.iloc[4999])
json.dump(info, open(HERE / "select_cpgs_info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
# full window-union list (ids, train-variance order) for the vocab-overlap count on the VM
import gzip
with gzip.open(HERE / "window_union_probes.txt.gz", "wt") as f:
    f.write("\n".join(win.probe) + "\n")
