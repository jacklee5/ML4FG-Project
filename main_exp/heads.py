"""Predict expression of many genes from one per-sample representation with two heads:

  ridge  multi-output ridge. Features standardized with train stats; one SVD of the train matrix
         gives val predictions for every gene x every penalty; the penalty is chosen PER GENE by
         val MSE from a log grid. Scored on test with the train-only fit (DeepMethyGene "B"
         convention). Also reported: ridge_refit = refit on train+val with each gene's selected
         penalty (more data, same penalties; never used to select anything).
  mlp    d -> hidden -> n_targets (one shared hidden layer for all genes), standardized inputs and
         targets, AdamW, early stopping on mean val MSE (standardized targets), best-epoch weights;
         dropout x weight-decay chosen from a small grid by val MSE (default 3 x 4).

Split (samples.csv): train = folds 1-7, val = fold 8 (selection only), test = folds 9-10 (scored).
Samples whose representation row has any NaN/inf are dropped from every split (e.g. the purity rep).

Metrics per target on test: pearson2 = squared Pearson correlation (0 if the prediction is constant,
as in geneEXPLORE) and cod = 1 - SSE/SST (coefficient of determination, can be < 0). Both are also
computed on the test samples that have CPE purity ("_pur" columns, n = 157 when all are available)
so that every representation can be compared with the purity-only baseline on identical samples.

Multi-row genes (6 genes with two expression rows): every row is a target; the per-gene summary
keeps, for each gene, the row with the higher VAL pearson2 for that head (column `picked`).

Usage:
  python heads.py --rep reps/pc50.npy [--name pc50] [--genes dmg500|all|first:N|<file>]
                  [--heads ridge mlp] [--out results] [--rep-samples ids.txt]
Representation: .npy float array (n_samples x d). Rows are in data/samples.csv order (873 rows),
or in the order of --rep-samples (text file, one sample.id per line, or a csv with a sample.id
column); samples missing from the representation are dropped.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mx_data import DATA, ROOT, load_samples, load_targets, load_Y

LAMBDAS = np.logspace(-3, 7, 41)


# ---------------------------------------------------------------- metrics
def pearson2(P, Y):
    """Column-wise squared Pearson correlation; 0 where either side is constant."""
    Pc = P - P.mean(0)
    Yc = Y - Y.mean(0)
    num = (Pc * Yc).sum(0)
    den = np.sqrt((Pc ** 2).sum(0) * (Yc ** 2).sum(0))
    out = np.zeros(P.shape[1])
    ok = den > 1e-12 * np.maximum(1.0, np.abs(num))
    ok &= (Pc ** 2).sum(0) > 1e-20 * len(P)
    out[ok] = (num[ok] / den[ok]) ** 2
    return out


def cod(P, Y):
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    sse = ((Y - P) ** 2).sum(0)
    return 1.0 - sse / np.maximum(sst, 1e-12)


# ---------------------------------------------------------------- data
def load_rep(path, rep_samples, samples):
    X = np.load(path).astype(np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if rep_samples:
        p = Path(rep_samples)
        ids = (pd.read_csv(p)["sample.id"].astype(str).values if p.suffix in (".csv", ".tsv") and
               "sample.id" in pd.read_csv(p, nrows=0, sep=None, engine="python").columns
               else np.array(p.read_text().split()))
        assert len(ids) == len(X), f"{len(ids)} sample ids for {len(X)} rows"
        pos = pd.Series(np.arange(len(ids)), index=ids)
        full = np.full((len(samples), X.shape[1]), np.nan)
        hit = samples["sample.id"].isin(pos.index).values
        full[hit] = X[pos[samples["sample.id"].values[hit]].values]
        X = full
    assert len(X) == len(samples), f"representation has {len(X)} rows, expected {len(samples)} (samples.csv order)"
    return X


def select_targets(spec, targets):
    if spec == "all":
        m = np.ones(len(targets), bool)
    elif spec == "dmg500":
        m = targets["in_dmg500"].values.astype(bool)
    elif spec.startswith("first:"):
        genes = pd.unique(targets["gene"])[: int(spec.split(":")[1])]
        m = targets["gene"].isin(genes).values
    else:
        genes = set(Path(spec).read_text().split())
        m = targets["gene"].isin(genes).values
    return np.flatnonzero(m)


# ---------------------------------------------------------------- ridge
def standardize(X, ref):
    mu, sd = X[ref].mean(0), X[ref].std(0)
    keep = sd > 1e-10
    return (X[:, keep] - mu[keep]) / sd[keep]


def ridge_fit_predict(X, Y, fit_idx, pred_idx, lam_per_target=None):
    """Ridge with intercept, features standardized on fit_idx.
    lam_per_target None -> return predictions for all LAMBDAS (n_lam, n_pred, n_targets);
    else -> predictions (n_pred, n_targets) with each target's own penalty."""
    Z = standardize(X, fit_idx)
    Zf, Zp = Z[fit_idx], Z[pred_idx]
    ymu = Y[fit_idx].mean(0)
    U, s, Vt = np.linalg.svd(Zf, full_matrices=False)
    keep = s > 1e-8 * s[0]
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    A = Zp @ Vt.T                                   # (n_pred, r)
    C = U.T @ (Y[fit_idx] - ymu)                    # (r, n_targets)
    if lam_per_target is None:
        return np.stack([(A * (s / (s ** 2 + lam))) @ C + ymu for lam in LAMBDAS])
    P = np.empty((len(pred_idx), Y.shape[1]))
    for lam in np.unique(lam_per_target):
        j = np.flatnonzero(lam_per_target == lam)
        P[:, j] = (A * (s / (s ** 2 + lam))) @ C[:, j] + ymu[j]
    return P


def run_ridge(X, Y, tr, va, te, refit=True):
    Pv = ridge_fit_predict(X, Y, tr, va)                         # (n_lam, n_val, T)
    val_mse = ((Pv - Y[va]) ** 2).mean(1)                        # (n_lam, T)
    best = val_mse.argmin(0)
    lam = LAMBDAS[best]
    edge_lo, edge_hi = np.mean(best == 0), np.mean(best == len(LAMBDAS) - 1)
    Pval = Pv[best, :, np.arange(Y.shape[1])].T                  # (n_val, T)
    del Pv
    out = {"ridge": dict(P_test=ridge_fit_predict(X, Y, tr, te, lam), P_val=Pval, lam=lam)}
    if refit:
        trva = np.concatenate([tr, va])
        out["ridge_refit"] = dict(P_test=ridge_fit_predict(X, Y, trva, te, lam), P_val=Pval, lam=lam)
    info = {"lambda_at_min_edge_frac": float(edge_lo), "lambda_at_max_edge_frac": float(edge_hi),
            "lambda_median": float(np.median(lam))}
    return out, info


# ---------------------------------------------------------------- mlp
def run_lasso(X, Y, tr, va, te, n_alphas=40, eps=1e-3, n_jobs=-1, tol=1e-3, max_iter=2000):
    """Per-target lasso. Features standardized with train stats; one coordinate-descent path per
    target on the train rows; the penalty is chosen PER TARGET by val MSE (same selection rule as
    run_ridge). Test is scored with the train-only fit at the selected penalty."""
    from joblib import Parallel, delayed
    from sklearn.linear_model import lasso_path

    Z = standardize(X, tr)
    Zf, Zv, Zt = Z[tr], Z[va], Z[te]
    ymu = Y[tr].mean(0)
    Yc = Y[tr] - ymu
    Yv = Y[va]

    def one(j):
        alphas, coefs, _ = lasso_path(Zf, Yc[:, j], n_alphas=n_alphas, eps=eps,
                                      tol=tol, max_iter=max_iter)
        pv = Zv @ coefs + ymu[j]                       # (n_val, n_alphas)
        b = int(((pv - Yv[:, j:j + 1]) ** 2).mean(0).argmin())
        c = coefs[:, b]
        return Zt @ c + ymu[j], pv[:, b], float(alphas[b]), int((c != 0).sum())

    res = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(one)(j) for j in range(Y.shape[1]))
    P_test = np.column_stack([r[0] for r in res])
    P_val = np.column_stack([r[1] for r in res])
    lam = np.array([r[2] for r in res])
    nz = np.array([r[3] for r in res])
    info = {"alpha_median": float(np.median(lam)), "nonzero_median": float(np.median(nz)),
            "nonzero_mean": float(nz.mean()), "n_alphas": n_alphas, "tol": tol,
            "max_iter": max_iter, "all_zero_frac": float((nz == 0).mean())}
    return {"lasso": dict(P_test=P_test, P_val=P_val, lam=lam)}, info


def run_mlp(X, Y, tr, va, te, hidden=256, dropout=0.2, wd=1e-2, lr=1e-3, batch=64,
            max_epochs=500, patience=30, seeds=(0,), device=None):
    import torch
    import torch.nn as nn
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    Z = standardize(X, tr)
    ymu, ysd = Y[tr].mean(0), Y[tr].std(0)
    ysd[ysd < 1e-8] = 1.0
    Ys = (Y - ymu) / ysd
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    Ztr, Ytr, Zva, Yva, Zte = t(Z[tr]), t(Ys[tr]), t(Z[va]), t(Ys[va]), t(Z[te])
    Pte, Pva, epochs, vbest = [], [], [], []
    for seed in seeds:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        net = nn.Sequential(nn.Linear(Z.shape[1], hidden), nn.GELU(), nn.Dropout(dropout),
                            nn.Linear(hidden, Y.shape[1])).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        best, best_state, best_ep, bad = np.inf, None, 0, 0
        for ep in range(max_epochs):
            net.train()
            perm = torch.randperm(len(tr), generator=g)
            for i in range(0, len(tr), batch):
                b = perm[i:i + batch].to(device)
                loss = ((net(Ztr[b]) - Ytr[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = ((net(Zva) - Yva) ** 2).mean().item()
            if v < best - 1e-6:
                best, best_ep, bad = v, ep, 0
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            Pte.append(net(Zte).cpu().numpy())
            Pva.append(net(Zva).cpu().numpy())
        epochs.append(best_ep + 1)
        vbest.append(best)
    P_test = np.mean(Pte, 0) * ysd + ymu
    P_val = np.mean(Pva, 0) * ysd + ymu
    return {"mlp": dict(P_test=P_test, P_val=P_val, lam=np.full(Y.shape[1], np.nan))}, \
           {"best_epochs": epochs, "val_mse_std": float(np.mean(vbest)), "device": device,
            "hidden": hidden, "dropout": dropout, "wd": wd}


def run_mlp_grid(X, Y, tr, va, te, dropouts, wds, seeds=(0,), **kw):
    """Pick (dropout, weight decay) by mean val MSE with seed 0, then (if more seeds) refit the
    chosen config as a seed ensemble. Val is used only for early stopping and this choice."""
    best = None
    grid = []
    for dr in dropouts:
        for wd in wds:
            res, info = run_mlp(X, Y, tr, va, te, dropout=dr, wd=wd, seeds=(seeds[0],), **kw)
            grid.append((dr, wd, round(info["val_mse_std"], 4), info["best_epochs"][0]))
            if best is None or info["val_mse_std"] < best[1]["val_mse_std"]:
                best = (res, info)
    res, info = best
    if len(seeds) > 1:
        res, info = run_mlp(X, Y, tr, va, te, dropout=info["dropout"], wd=info["wd"], seeds=seeds, **kw)
    info["grid(dropout,wd,val_mse,epochs)"] = grid
    return res, info


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--rep-samples", default=None)
    ap.add_argument("--genes", default="all")
    ap.add_argument("--heads", nargs="+", default=["ridge", "mlp"],
                    choices=["ridge", "mlp", "lasso"])
    ap.add_argument("--lasso-alphas", type=int, default=40)
    ap.add_argument("--lasso-jobs", type=int, default=-1)
    ap.add_argument("--lasso-tol", type=float, default=1e-3)
    ap.add_argument("--lasso-max-iter", type=int, default=2000)
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--mlp-hidden", type=int, default=256)
    ap.add_argument("--mlp-dropout", type=float, nargs="+", default=[0.0, 0.1, 0.3],
                    help="grid, chosen on val")
    ap.add_argument("--mlp-wd", type=float, nargs="+", default=[0.1, 1.0, 3.0, 10.0], help="grid, chosen on val (AdamW decoupled decay)")
    ap.add_argument("--mlp-lr", type=float, default=1e-3)
    ap.add_argument("--mlp-seeds", type=int, default=1, help="ensemble size (predictions averaged)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    name = args.name or Path(args.rep).stem

    samples = load_samples()
    targets = load_targets()
    cols = select_targets(args.genes, targets)
    tg = targets.iloc[cols].reset_index(drop=True)
    Y = load_Y(cols).astype(np.float64)
    X = load_rep(args.rep, args.rep_samples, samples)
    ok = np.isfinite(X).all(1)
    split = samples["split"].values
    tr, va, te = (np.flatnonzero(ok & (split == s)) for s in ("train", "val", "test"))
    te_pur = np.isfinite(samples["purity"].values[te])
    print(f"[{name}] d={X.shape[1]}  targets={len(cols)} ({tg.gene.nunique()} genes)  "
          f"n train/val/test = {len(tr)}/{len(va)}/{len(te)} (test with purity: {te_pur.sum()})", flush=True)

    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    gx = pd.read_csv(DATA / "genes.csv").set_index("gene")["geneEXPLORE_R2_10fold"]
    rows = []
    for head in args.heads:
        t0 = time.time()
        if head == "ridge":
            res, info = run_ridge(X, Y, tr, va, te, refit=not args.no_refit)
        elif head == "lasso":
            res, info = run_lasso(X, Y, tr, va, te, n_alphas=args.lasso_alphas,
                                  n_jobs=args.lasso_jobs, tol=args.lasso_tol,
                                  max_iter=args.lasso_max_iter)
        else:
            res, info = run_mlp_grid(X, Y, tr, va, te, args.mlp_dropout, args.mlp_wd,
                                     seeds=tuple(range(args.mlp_seeds)), hidden=args.mlp_hidden,
                                     lr=args.mlp_lr, device=args.device)
        secs = time.time() - t0
        for hname, r in res.items():
            P, Pv = r["P_test"], r["P_val"]
            df = tg[["target", "gene", "n_rows"]].copy()
            df["lambda"] = r["lam"]
            df["val_pearson2"] = pearson2(Pv, Y[va])
            df["test_pearson2"] = pearson2(P, Y[te])
            df["test_cod"] = cod(P, Y[te])
            df["test_pearson2_pur"] = pearson2(P[te_pur], Y[te][te_pur])
            df["test_cod_pur"] = cod(P[te_pur], Y[te][te_pur])
            df["geneEXPLORE_R2_10fold"] = gx.reindex(df.gene).values
            best_row = df.groupby("gene")["val_pearson2"].transform("max")
            df["picked"] = (df["val_pearson2"] == best_row) & ~df.duplicated(["gene", "val_pearson2"])
            df.to_csv(out_dir / f"{hname}_per_target.tsv", sep="\t", index=False, float_format="%.5g")
            g = df[df.picked]
            row = dict(rep=name, head=hname, d=X.shape[1], n_genes=len(g), n_targets=len(df),
                       n_train=len(tr), n_val=len(va), n_test=len(te), n_test_pur=int(te_pur.sum()),
                       mean_pearson2=g.test_pearson2.mean(), median_pearson2=g.test_pearson2.median(),
                       mean_cod=g.test_cod.mean(), median_cod=g.test_cod.median(),
                       mean_pearson2_pur=g.test_pearson2_pur.mean(), median_pearson2_pur=g.test_pearson2_pur.median(),
                       mean_cod_pur=g.test_cod_pur.mean(),
                       seconds=round(secs, 2), genes_spec=args.genes, info=json.dumps(info))
            rows.append(row)
            print(f"  {hname:12s} mean/median pearson2 {row['mean_pearson2']:.4f}/{row['median_pearson2']:.4f}  "
                  f"cod {row['mean_cod']:.4f}/{row['median_cod']:.4f}  "
                  f"[pur n={row['n_test_pur']}: {row['mean_pearson2_pur']:.4f}]  {secs:.1f}s  {info}", flush=True)
    summ = pd.DataFrame(rows)
    summ.to_csv(out_dir / "summary.tsv", sep="\t", index=False, float_format="%.5g")
    allf = Path(args.out) / "summary_all.tsv"
    summ.to_csv(allf, sep="\t", index=False, float_format="%.5g", mode="a", header=not allf.exists())


if __name__ == "__main__":
    main()
