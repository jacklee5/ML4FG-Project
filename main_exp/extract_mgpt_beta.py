"""Extract MethylGPT-vocabulary CpGs x the 873 study samples from the Xena 450K BRCA matrix.

Streams geneEXPLORER/HumanMethylation450_BRCA (rows = probes, columns = 15-char TCGA barcodes,
values = beta, NaN/empty for missing) and keeps only rows whose probe ID is in mgpt_vocab.txt and
the columns of data/samples.csv (in that order). Missing values stay NaN (MethylGPT: do not impute).

Outputs (data/):
  mgpt_beta.f32        float32, row-major, n_samples x n_cpg (samples.csv order), NaN = missing
  mgpt_beta_cpgs.txt   CpG IDs of the columns, in vocab order (only those present in the file)
  mgpt_beta_shape.txt  n_samples / n_cpg / dtype / layout
  mgpt_beta_missing_per_sample.tsv, mgpt_beta_missing_per_cpg.tsv  NaN fractions

Load with:  load_mgpt_beta()  ->  (X [n_samples x n_cpg] float32 memmap/array, cpgs list, sample ids)
Usage: python extract_mgpt_beta.py   (from main_exp/)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SRC = ROOT.parent / "geneEXPLORER" / "HumanMethylation450_BRCA"
VOCAB = ROOT / "mgpt_vocab.txt"
OUT = DATA / "mgpt_beta.f32"
CPGS = DATA / "mgpt_beta_cpgs.txt"
SHAPE = DATA / "mgpt_beta_shape.txt"


def load_mgpt_beta(mmap=True):
    """(X, cpgs, sample_ids): X is n_samples x n_cpg float32 with NaN for missing."""
    shp = dict(l.split(None, 1) for l in SHAPE.read_text().splitlines() if l.strip())
    n, p = int(shp["n_samples"]), int(shp["n_cpg"])
    X = np.memmap(OUT, np.float32, "r", shape=(n, p)) if mmap else np.fromfile(OUT, np.float32).reshape(n, p)
    cpgs = CPGS.read_text().split()
    ids = pd.read_csv(DATA / "samples.csv")["sample.id"].tolist()
    return X, cpgs, ids


def _f(v):
    try:
        return float(v)
    except ValueError:
        return np.nan  # "", "NA", "NaN", "null"


def main():
    t0 = time.time()
    vocab = VOCAB.read_text().split()
    vset = set(vocab)
    samples = pd.read_csv(DATA / "samples.csv")
    ids = samples["sample.id"].tolist()
    if len(set(ids)) != len(ids):
        sys.exit(f"duplicated sample.id in samples.csv: {pd.Series(ids)[pd.Series(ids).duplicated()].tolist()}")

    rows = {}
    with open(SRC) as fh:
        header = fh.readline().rstrip("\n").split("\t")[1:]
        hs = pd.Series(header)
        dups = sorted(set(hs[hs.duplicated()]))
        print(f"file columns: {len(header)}  duplicated barcodes in header: {len(dups)} {dups[:10]}")
        pos = {}
        for j, b in enumerate(header):
            pos.setdefault(b, j)  # first occurrence
        unmatched = [s for s in ids if s not in pos]
        dup_used = [s for s in ids if s in set(dups)]
        print(f"samples.csv: {len(ids)}  matched: {len(ids) - len(unmatched)}  unmatched: {unmatched}  "
              f"duplicated-and-used: {dup_used}")
        if unmatched:
            sys.exit("unmatched samples; stopping")
        cols = np.array([pos[s] for s in ids])
        n_lines = 0
        for line in fh:
            n_lines += 1
            k = line.find("\t")
            cg = line[:k]
            if cg not in vset:
                continue
            if cg in rows:
                print(f"  duplicated probe row {cg}; keeping first")
                continue
            v = line[k + 1:].rstrip("\n").split("\t")
            rows[cg] = np.array([_f(v[j]) for j in cols], np.float32)
    print(f"scanned {n_lines} probe rows in {time.time() - t0:.0f}s; vocab CpGs found: {len(rows)} / {len(vocab)}")

    cpgs = [c for c in vocab if c in rows]
    X = np.stack([rows[c] for c in cpgs], 1)  # n_samples x n_cpg
    bad = np.isfinite(X) & ((X < 0) | (X > 1))
    print(f"values outside [0,1]: {bad.sum()}  min {np.nanmin(X):.4f} max {np.nanmax(X):.4f}")
    X.astype(np.float32).tofile(OUT)
    CPGS.write_text("\n".join(cpgs) + "\n")
    SHAPE.write_text(f"n_samples {X.shape[0]}\nn_cpg {X.shape[1]}\ndtype float32\nlayout row-major samples x cpgs (samples.csv order)\n")

    miss = np.isnan(X)
    ps, pc = miss.mean(1), miss.mean(0)
    pd.DataFrame({"sample.id": ids, "nan_frac": ps}).to_csv(DATA / "mgpt_beta_missing_per_sample.tsv", sep="\t", index=False)
    pd.DataFrame({"cpg": cpgs, "nan_frac": pc}).to_csv(DATA / "mgpt_beta_missing_per_cpg.tsv", sep="\t", index=False)
    q = [0, .25, .5, .75, .9, .99, 1]
    print(f"shape {X.shape}; overall NaN fraction {miss.mean():.5f}")
    print("per-sample NaN frac quantiles", dict(zip(q, np.round(np.quantile(ps, q), 5))))
    print("per-CpG NaN frac quantiles   ", dict(zip(q, np.round(np.quantile(pc, q), 5))))
    for th in (0, 0.05, 0.2, 0.5, 0.99):
        print(f"  CpGs with NaN frac > {th}: {(pc > th).sum()}")
    print(f"  CpGs all-NaN: {(pc == 1).sum()}; samples with NaN frac > 0.05: {(ps > 0.05).sum()}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
