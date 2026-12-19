"""Loaders for the main-experiment data exported by export_data.R (all paths relative to main_exp/)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def shapes():
    return {k: int(v) for k, v in (l.split() for l in (DATA / "shapes.txt").read_text().splitlines())}


def load_samples():
    """873 samples in the canonical order (= rows of Y.f32, meth.f32 and every representation)."""
    return pd.read_csv(DATA / "samples.csv", dtype={"sample_type": str})


def load_targets():
    """One row per column of Y.f32 (13,988 targets: 13,982 genes, 6 of them with a second row '__2')."""
    return pd.read_csv(DATA / "targets.csv")


def load_Y(cols=None):
    """Expression (log2 RSEM, as in geneEXPLORE), samples x targets float32."""
    s = shapes()
    Y = np.fromfile(DATA / "Y.f32", dtype=np.float32).reshape(s["n_samples"], s["n_targets"])
    return Y if cols is None else Y[:, cols]


def load_probes():
    """One row per column of meth.f32: probe id, hg19 chr/pos/strand, dmg_col (column in
    DeepMethyGene/data/meth.f32, -1 if absent there)."""
    return pd.read_csv(DATA / "probes.csv")


def load_meth_memmap():
    """Methylation M-values (already imputed by geneEXPLORE's preprocessing), samples x 395,505
    probes, float32, as a read-only memmap (1.38 GB on disk; slice it rather than copying it all)."""
    s = shapes()
    return np.memmap(DATA / "meth.f32", dtype=np.float32, mode="r", shape=(s["n_samples"], s["n_probes"]))


def m_to_beta(m):
    """Beta value from an M-value: beta = 2^M / (1 + 2^M) (log2 M-values). Imputation was done on
    the M-value scale in geneEXPLORE's preprocessing, so the beta view is complete (no NaN)."""
    m = np.asarray(m, dtype=np.float32)
    return 1.0 / (1.0 + np.exp2(-m))


def meth_beta_for_probes(probe_ids):
    """Beta matrix (samples x len(probe_ids)) for a list of CpG ids, e.g. a foundation model's input
    vocabulary. Probes absent from the data come back as NaN columns (the model must treat them as
    missing). Returns (beta, present_mask)."""
    probes = load_probes()
    pos = pd.Series(probes["col"].values, index=probes["probe"].values)
    idx = pos.reindex(list(probe_ids))
    present = idx.notna().values
    M = load_meth_memmap()
    out = np.full((M.shape[0], len(idx)), np.nan, dtype=np.float32)
    cols = idx.values[present].astype(np.int64)
    order = np.argsort(cols)                       # sorted column reads are much faster on a memmap
    out[:, np.flatnonzero(present)[order]] = m_to_beta(M[:, cols[order]])
    return out, present
