"""Build the compact CpGPT input from the raw Xena 450k file (run on the laptop).

Reads ../geneEXPLORER/HumanMethylation450_BRCA (rows = cg probes, columns = TCGA barcodes, beta
values, NaN/empty = missing), keeps the 873 samples of data/samples.csv in that order, drops probes
that are missing in all 873 samples, and keeps every other NaN as NaN (CpGPT ignores missing values;
no imputation).

Outputs (main_exp/cpgpt/input/):
  beta.npy     float32, n_samples x n_probes (samples.csv order)
  probes.txt   probe IDs (columns of beta.npy)
  samples.txt  sample IDs (rows of beta.npy)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT.parent / "geneEXPLORER" / "HumanMethylation450_BRCA"
OUT = HERE / "input"
OUT.mkdir(exist_ok=True)

samples = pd.read_csv(ROOT / "data" / "samples.csv")["sample.id"].astype(str).values
with open(RAW) as f:
    header = f.readline().rstrip("\n").split("\t")
    col = {s: i for i, s in enumerate(header)}
    missing = [s for s in samples if s not in col]
    assert not missing, f"{len(missing)} samples not in the raw file, e.g. {missing[:3]}"
    idx = np.array([col[s] for s in samples]) - 1  # position among value fields
    probes, rows = [], []
    for k, line in enumerate(f):
        parts = line.rstrip("\n").split("\t")
        v = np.array([x if x not in ("", "NA", "nan", "NaN") else "nan" for x in parts[1:]], dtype=np.float32)[idx]
        if np.isnan(v).all():
            continue
        probes.append(parts[0])
        rows.append(v)
        if k % 50000 == 0:
            print(k, len(probes), flush=True)
print(f"raw probes read: {k + 1}; kept (not all-NaN in the 873 samples): {len(probes)}")
X = np.ascontiguousarray(np.stack(rows, 1))  # samples x probes
del rows
np.save(OUT / "beta.npy", X)
(OUT / "probes.txt").write_text("\n".join(probes) + "\n")
(OUT / "samples.txt").write_text("\n".join(samples) + "\n")
print("shape", X.shape, "NaN fraction", float(np.isnan(X).mean()),
      "range", float(np.nanmin(X)), float(np.nanmax(X)))
