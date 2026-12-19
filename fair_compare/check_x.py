"""Check that the X built in R from BRCA.data.Rdata (enet_fixed_split.R) equals the float32 X that DMG
trained on (DeepMethyGene/data), by comparing per-probe column means in DMG's probe order.
Usage (from repo root): DeepMethyGene/.venv/bin/python fair_compare/check_x.py"""
import numpy as np, pandas as pd
D = "DeepMethyGene/data"
genes = list(dict.fromkeys(pd.read_csv("DeepMethyGene/cloud_results/dmg_bf16.tsv", sep="\t").gene))
g = pd.read_csv(f"{D}/genes.csv").set_index("gene").loc[genes]
pidx = np.fromfile(f"{D}/probe_idx.i32", dtype=np.int32)
M = np.memmap(f"{D}/meth.f32", dtype=np.float32, mode="r", shape=(873, 367284))
cm = np.asarray(M, dtype=np.float32).mean(0, dtype=np.float64)
dmg = np.concatenate([cm[pidx[o:o + n]] for o, n in zip(g.offset, g.n_probes)])
r = np.fromfile("fair_compare/out/enet_x_colmeans.f64")
assert len(r) == len(dmg), (len(r), len(dmg))
print(f"{len(r)} probe columns; max |colmean_R - colmean_DMG| = {np.abs(r - dmg).max():.2e}")
