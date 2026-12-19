"""DeepMethyGene on a fixed train/val/test split, two protocols.

Architecture and training hyperparameters follow Model/DeepMethyGene.py from
https://github.com/yaoyao-11/DeepMethyGene (Yan et al., BMC Bioinformatics 2025):
AdaptiveRegressionCNN, Adam lr=1e-3, MSE, full-batch, max 700 epochs, patience 90, seed 42.

Split (from prepare_data.R): geneEXPLORER's patient-grouped folds 1-7 = train, 8 = val, 9-10 = test.

  A  "as published": train on train+val, early-stop on the *test* set, and score the last-epoch
     weights (the original saves best weights with model.state_dict() without copying, so the
     "restore best" is a no-op). The cross-fold weight carry-over bug in the original 5-fold loop
     has no equivalent with a single split and is not reproduced.
  B  "fixed": train on train, early-stop on val, restore a real copy of the best weights,
     score once on the untouched test set.
  C  "published 5-fold loop", reproducing cross_validation() in Model/DeepMethyGene.py exactly:
     all samples (ignores the split), rows shuffled (random_state=1) then KFold(5, shuffle=True,
     random_state=42), so folds are random, not patient-grouped. ONE model instance is trained
     through all 5 folds (each fold gets a new Adam and resets the early-stop counter, but keeps the
     previous folds' weights), early-stops on the val fold, scores last-epoch weights on that val
     fold. Score = mean of the 5 per-fold squared Pearson r. Per-fold rows go to <out>.folds.tsv;
     out-of-fold predictions for all samples go to the preds file.

Score = squared Pearson correlation on test (as in DeepMethyGene and geneEXPLORE).
Training is full-batch as in the original; the batch is processed in micro-batches with
gradient accumulation (exactly equivalent, the model has no batch-dependent layers) so large
genes fit in memory.

Usage: .venv/bin/python train.py --variants A B [--max-genes N] [--out results/dmg.tsv]
Appends one row per (gene, variant) and skips rows already present, so it resumes after a stop.
"""
import argparse, copy, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--out", default="results/dmg.tsv")
p.add_argument("--variants", nargs="+", default=["A", "B"], choices=["A", "B", "C"])
p.add_argument("--genes", nargs="*", help="only these genes")
p.add_argument("--max-genes", type=int, default=0)
p.add_argument("--epochs", type=int, default=700)
p.add_argument("--patience", type=int, default=90)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
p.add_argument("--amp", action="store_true", help="bf16 autocast (~2x faster on MPS; not in the original)")
p.add_argument("--act-budget-gb", type=float, default=1.5, help="activation memory per micro-batch")
args = p.parse_args()
dev = torch.device(args.device)


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x):
        out = self.conv2(self.act(self.conv1(x)))
        return self.act(out + x)


class AdaptiveRegressionCNN(nn.Module):
    def __init__(self, L):
        super().__init__()
        c1, c2 = min(64, L // 10), min(32, L // 20)  # as in the original code (caps, not minimums)
        self.conv1 = nn.Conv1d(1, c1, 3, padding=1)
        self.res1 = ResidualBlock(c1)
        self.conv2 = nn.Conv1d(c1, c2, 3, padding=1)
        self.res2 = ResidualBlock(c2)
        self.act = nn.LeakyReLU(0.01)
        self.fc1 = nn.Linear(c2 * L, 512)  # padding=1, kernel 3 keeps length L
        self.fc2 = nn.Linear(512, 1)

    def forward(self, x):
        x = self.res1(self.act(self.conv1(x)))
        x = self.res2(self.act(self.conv2(x)))
        return self.fc2(self.act(self.fc1(x.flatten(1))))


def sync():
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def amp():
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp)


def predict(model, x, mb):
    with torch.no_grad(), amp():
        return torch.cat([model(x[i:i + mb]).float() for i in range(0, len(x), mb)])


def train_one(L, x_tr, y_tr, x_mon, y_mon, restore_best, model=None):
    if model is None:  # C passes in the model carried over from the previous fold
        torch.manual_seed(42)
        model = AdaptiveRegressionCNN(L).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # ~12 saved activations of 64 x L floats per sample in forward+backward
    mb = max(8, int(args.act_budget_gb * 1e9 / (L * 64 * 4 * 12)))
    n = len(x_tr)
    best, best_epoch, count, best_state = float("inf"), -1, 0, None
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        for i in range(0, n, mb):  # full-batch MSE = sum of micro-batch squared errors / n
            xb, yb = x_tr[i:i + mb], y_tr[i:i + mb]
            with amp():
                out = model(xb)
            (((out.float() - yb) ** 2).sum() / n).backward()
        opt.step()
        model.eval()
        val_loss = ((predict(model, x_mon, mb) - y_mon) ** 2).mean().item()
        if not math.isfinite(val_loss):
            break
        if val_loss < best:
            best, best_epoch, count = val_loss, epoch, 0
            if restore_best:
                best_state = copy.deepcopy(model.state_dict())
        else:
            count += 1
            if count >= args.patience:
                break
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    return model, mb, epoch + 1, best_epoch + 1


def r2(pred, y):
    pred, y = pred.flatten().cpu().numpy().astype(np.float64), y.flatten().cpu().numpy().astype(np.float64)
    if pred.std() == 0 or y.std() == 0:
        return 0.0, 0.0
    r = np.corrcoef(pred, y)[0, 1]
    return r * r, 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ---- data ----
shape = dict(l.split() for l in open(os.path.join(args.data, "meth.shape")))
n_s, n_p = int(shape["n_samples"]), int(shape["n_probes"])
meth = np.memmap(os.path.join(args.data, "meth.f32"), dtype=np.float32, mode="r", shape=(n_s, n_p))
pidx = np.fromfile(os.path.join(args.data, "probe_idx.i32"), dtype=np.int32)
genes = pd.read_csv(os.path.join(args.data, "genes.csv"))
expr = pd.read_csv(os.path.join(args.data, "expr.csv"), index_col=0)
samples = pd.read_csv(os.path.join(args.data, "samples.csv"))
assert list(expr.index) == list(samples["sample.id"])
split = samples["split"].values
idx = {s: np.where(split == s)[0] for s in ("train", "val", "test")}
idx["trainval"] = np.sort(np.concatenate([idx["train"], idx["val"]]))

if args.genes:
    genes = genes[genes.gene.isin(args.genes)]
if args.max_genes:
    # random subset (genes.csv is in genome order, so head() would take only the first chromosomes)
    genes = genes.sample(n=min(args.max_genes, len(genes)), random_state=0).sort_index()

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
done = set()
if os.path.exists(args.out):
    prev = pd.read_csv(args.out, sep="\t")
    done = set(zip(prev.gene, prev.variant))
else:
    with open(args.out, "w") as f:
        f.write("gene\tvariant\tn_probes\tr2_test\tr2_coef_det\tepochs\tbest_epoch\tmicro_batch\tseconds\n")

# Test-set predictions, long format, next to the results file (results/x.tsv -> results/x.preds.tsv).
# Predictions are written before the results row, so after a crash between the two writes the
# preds file can hold rows for an unfinished (gene, variant); drop those here, it gets retrained.
preds_out = os.path.splitext(args.out)[0] + ".preds.tsv"
test_ids = samples["sample.id"].values[idx["test"]]
if os.path.exists(preds_out):
    pr = pd.read_csv(preds_out, sep="\t")
    keep = [(g, v) in done for g, v in zip(pr.gene, pr.variant)]
    if not all(keep):
        pr[keep].to_csv(preds_out, sep="\t", index=False)
else:
    with open(preds_out, "w") as f:
        f.write("gene\tvariant\tsample.id\ty\tpred\n")

# C: the published fold assignment. pandas df.sample(frac=1, random_state=1) is
# RandomState(1).permutation(n); sklearn KFold(5, shuffle=True, random_state=42) shuffles
# arange(n) with RandomState(42) and cuts it into n//5 (+1 for the first n%5) contiguous folds.
n_all = len(samples)
perm = np.random.RandomState(1).permutation(n_all)
kf = np.arange(n_all); np.random.RandomState(42).shuffle(kf)
sizes = [n_all // 5 + (1 if k < n_all % 5 else 0) for k in range(5)]
cv_val = [perm[kf[sum(sizes[:k]):sum(sizes[:k + 1])]] for k in range(5)]  # sample rows per val fold
folds_out = os.path.splitext(args.out)[0] + ".folds.tsv"
if os.path.exists(folds_out):  # drop fold rows of a gene whose C row was never written (crash)
    fo = pd.read_csv(folds_out, sep="\t")
    keep = [(g, "C") in done for g in fo.gene]
    if not all(keep):
        fo[keep].to_csv(folds_out, sep="\t", index=False)
elif "C" in args.variants:
    with open(folds_out, "w") as f:
        f.write("gene\tfold\tn_val\tr2\tr2_coef_det\tepochs\tbest_epoch\n")


def run_cv5(row, X, Y, t0, gi):
    model, fold_rows, oof = None, [], np.zeros(n_all, dtype=np.float32)
    for k, va in enumerate(cv_val):
        tr = np.setdiff1d(perm, va, assume_unique=True)
        tr = perm[np.isin(perm, tr)]  # keep the shuffled row order of the original
        tr_t, va_t = torch.from_numpy(tr).to(dev), torch.from_numpy(va).to(dev)
        model, mb, ep, best_ep = train_one(row.n_probes, X[tr_t], Y[tr_t], X[va_t], Y[va_t],
                                           restore_best=False, model=model)
        model.eval()
        pv = predict(model, X[va_t], mb)
        a, b = r2(pv, Y[va_t])
        oof[va] = pv.flatten().cpu().numpy()
        fold_rows.append((k + 1, len(va), a, b, ep, best_ep))
    sync()
    secs = time.time() - t0
    r2p, r2d = np.mean([f[2] for f in fold_rows]), np.mean([f[3] for f in fold_rows])
    with open(folds_out, "a") as f:
        for fr in fold_rows:
            f.write(f"{row.gene}\t{fr[0]}\t{fr[1]}\t{fr[2]:.6f}\t{fr[3]:.6f}\t{fr[4]}\t{fr[5]}\n")
    with open(preds_out, "a") as f:
        for sid, yv, pv in zip(samples["sample.id"].values, Y.flatten().tolist(), oof.tolist()):
            f.write(f"{row.gene}\tC\t{sid}\t{yv:.6f}\t{pv:.6f}\n")
    with open(args.out, "a") as f:
        f.write(f"{row.gene}\tC\t{row.n_probes}\t{r2p:.6f}\t{r2d:.6f}\t{sum(fr[4] for fr in fold_rows)}"
                f"\t-1\t{mb}\t{secs:.1f}\n")
    print(f"[{gi + 1}/{len(genes)}] {row.gene} C L={row.n_probes} mean fold r2={r2p:.3f} folds="
          + ",".join(f"{fr[2]:.2f}" for fr in fold_rows) + " epochs=" + ",".join(str(fr[4]) for fr in fold_rows)
          + f" {secs:.0f}s (total {(time.time() - t_all) / 60:.1f} min)", flush=True)


print(f"device={dev} genes={len(genes)} variants={args.variants} split sizes:",
      {k: len(v) for k, v in idx.items()}, flush=True)
t_all = time.time()
for gi, row in enumerate(genes.itertuples(index=False)):
    todo = [v for v in args.variants if (row.gene, v) not in done]
    if not todo:
        continue
    cols = pidx[row.offset:row.offset + row.n_probes]
    X = torch.from_numpy(np.ascontiguousarray(meth[:, cols])).unsqueeze(1).to(dev)  # samples x 1 x L
    Y = torch.tensor(expr[row.gene].values, dtype=torch.float32).unsqueeze(1).to(dev)
    sel = {k: torch.from_numpy(v).to(dev) for k, v in idx.items()}
    for v in todo:
        t0 = time.time()
        if v == "C":
            run_cv5(row, X, Y, t0, gi)
            continue
        if v == "A":
            model, mb, ep, best_ep = train_one(row.n_probes, X[sel["trainval"]], Y[sel["trainval"]],
                                               X[sel["test"]], Y[sel["test"]], restore_best=False)
        else:
            model, mb, ep, best_ep = train_one(row.n_probes, X[sel["train"]], Y[sel["train"]],
                                               X[sel["val"]], Y[sel["val"]], restore_best=True)
        model.eval()
        pred_test = predict(model, X[sel["test"]], mb)
        r2p, r2d = r2(pred_test, Y[sel["test"]])
        sync()
        secs = time.time() - t0
        with open(preds_out, "a") as f:
            for sid, yv, pv in zip(test_ids, Y[sel["test"]].flatten().tolist(), pred_test.flatten().tolist()):
                f.write(f"{row.gene}\t{v}\t{sid}\t{yv:.6f}\t{pv:.6f}\n")
        with open(args.out, "a") as f:
            f.write(f"{row.gene}\t{v}\t{row.n_probes}\t{r2p:.6f}\t{r2d:.6f}\t{ep}\t{best_ep}\t{mb}\t{secs:.1f}\n")
        print(f"[{gi + 1}/{len(genes)}] {row.gene} {v} L={row.n_probes} r2={r2p:.3f} "
              f"epochs={ep} best={best_ep} {secs:.0f}s (total {(time.time() - t_all) / 60:.1f} min)", flush=True)
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()
