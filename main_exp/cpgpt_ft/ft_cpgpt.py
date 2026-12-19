"""Fine-tune CpGPT2M ("small" checkpoint) end-to-end to predict 13,988 expression targets (runs on the VM).

Path: minimal PyTorch loop around the library's own network (cpgpt.model.components.model.CpGPT,
loaded with CpGPTInferencer.load_cpgpt_model from small.ckpt). Each step reproduces the library's
fine-tuning forward pass with generative_splits = 1 (CpGPTLitModule._forward_pass: every non-missing
CpG is input): net.encode_sequence(DNA embeddings) -> net.encode_sample(meth, ..., mask_na) -> CLS
embedding h (128-d) -> head. Missing betas: meth NaN -> 0 and masked (key padding), as in the library.
Heads:
  linear : nn.Linear(128 -> 13,988) with bias (default)
  cond   : the library's condition decoder, y = <g_cond(T), h> with 13,988 learnable condition tokens
           (paper eq. 15), plus a per-target bias
Loss: MSE on targets standardized with TRAIN mean/sd (mean over targets and samples).
Split: train = folds 1-7 (fit), val = fold 8 (early stopping, best-epoch weights; selection of all
settings), test = folds 9-10 -- NOT loaded or predicted here (see score_ft.py).
Modes: ft (encoder + head trained; encoder lr / head lr) | frozenhead (encoder frozen in eval mode;
only the head is trained, on the fixed CLS embeddings).

Outputs (--out DIR): curve.tsv (epoch, train_loss, val_mse, seconds), best.pt (best-epoch state of the
trained parts), val_pred.npy (val predictions, original units), run.json (settings + best val MSE).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

H = Path(os.environ.get("CPGPT_HOME", Path.home() / "cpgpt"))
DEP = H / "dependencies"
FT = H / "ft"
DATA = H / "main_exp" / "data"


def load_net(head_kind):
    from cpgpt.infer.cpgpt_inferencer import CpGPTInferencer
    inf = CpGPTInferencer(dependencies_dir=str(DEP), data_dir=str(FT / "work"))
    config = inf.load_cpgpt_config(str(DEP / "model" / "config" / "small.yaml"))
    model = inf.load_cpgpt_model(config, model_ckpt_path=str(DEP / "model" / "weights" / "small.ckpt"),
                                 strict_load=True)
    net = model.net
    # With use_condition_decoder False, encode_sample in train mode randomly returns the CLS token or the
    # mean of CpG tokens (pretraining trick). Fine-tuning (library path) sets use_condition_decoder True,
    # which always returns CLS; reproduce that.
    net.use_condition_decoder = True
    return net, config


class CondHead(nn.Module):
    """Library-style condition decoder: y_k = <MLP(t_k), h> + b_k."""

    def __init__(self, net, n_out, d):
        super().__init__()
        from cpgpt.model.components.modules import MLPBlock
        self.tokens = nn.Parameter(torch.randn(n_out, d) * 0.1)
        self.dec = MLPBlock(net.d_embedding, net.d_hidden, net.d_embedding, net.dropout, n_blocks=net.n_mlp_blocks,
                            out_bias=True, activation=net.activation, bias=net.mlp_block_bias,
                            norm_type=net.mlp_block_norm_type, pre_norm=net.mlp_block_pre_norm,
                            post_norm=net.mlp_block_post_norm)
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, h):
        return h @ self.dec(self.tokens[None])[0].T + self.bias


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["ft", "frozenhead"], default="ft")
    ap.add_argument("--head", choices=["linear", "cond"], default="linear")
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--head-dropout", type=float, default=0.0, help="dropout on the 128-d embedding")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export-embedding", default=None, help="save frozen CLS embeddings (873 x 128) here and exit")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    t_start = time.time()

    inp = torch.load(FT / "inputs.pt")
    samples = pd.read_csv(DATA / "samples.csv")
    assert list(samples["sample.id"].astype(str)) == inp["samples"]
    meth_all = inp["meth"]                       # (873, 5000) beta, NaN = missing
    mask_all = torch.isnan(meth_all)
    meth_all = torch.nan_to_num(meth_all, nan=0.0)
    dna = inp["dna_embeddings"].to(dev)[None]    # (1, 5000, 1024) identical for every sample
    chroms = inp["chroms"].long().to(dev)[None]
    positions = inp["positions"].long().to(dev)[None]
    split = samples["split"].values
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    # test rows (split == "test") are never touched in this script

    net, config = load_net(args.head)
    net.to(dev)

    def encode(idx, train_mode):
        net.train(train_mode)
        b = len(idx)
        m = meth_all[idx].to(dev)
        mk = mask_all[idx].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seq = net.encode_sequence(dna).expand(b, -1, -1)
            h = net.encode_sample(meth=m, sequence_embeddings=seq, chroms=chroms.expand(b, -1),
                                  positions=positions.expand(b, -1), mask_na=mk)
        return h.float()

    if args.export_embedding:
        net.eval()
        with torch.no_grad():
            E = torch.cat([encode(np.arange(i, min(i + 32, len(samples))), False)
                           for i in range(0, len(samples), 32)]).cpu().numpy()
        np.save(args.export_embedding, E.astype(np.float32))
        print("embedding", E.shape, "finite", np.isfinite(E).all(), "std", E.std(0).mean())
        return

    # targets: train-standardized (only train rows used for mean/sd)
    T = int(open(DATA / "shapes.txt").read().split("n_targets")[1].split()[0])
    Y = np.fromfile(DATA / "Y.f32", dtype=np.float32).reshape(len(samples), T)
    ymu, ysd = Y[tr].mean(0), Y[tr].std(0)
    ysd[ysd < 1e-8] = 1.0
    Ytr = torch.tensor((Y[tr] - ymu) / ysd, device=dev)
    Yva = torch.tensor((Y[va] - ymu) / ysd, device=dev)

    d = net.d_embedding
    head = (nn.Linear(d, T) if args.head == "linear" else CondHead(net, T, d)).to(dev)
    drop = nn.Dropout(args.head_dropout)

    frozen = args.mode == "frozenhead"
    if frozen:
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
        with torch.no_grad():
            Etr = torch.cat([encode(tr[i:i + 32], False) for i in range(0, len(tr), 32)])
            Eva = torch.cat([encode(va[i:i + 32], False) for i in range(0, len(va), 32)])
        groups = [{"params": head.parameters(), "lr": args.lr_head}]
    else:
        groups = [{"params": [p for p in net.parameters() if p.requires_grad], "lr": args.lr_enc},
                  {"params": head.parameters(), "lr": args.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    n_trainable = sum(p.numel() for g in groups for p in g["params"])

    def predict_val():
        head.eval()
        with torch.no_grad():
            h = Eva if frozen else torch.cat([encode(va[i:i + 32], False) for i in range(0, len(va), 32)])
            return head(h)

    g = torch.Generator().manual_seed(args.seed)
    best, best_ep, bad, step = math.inf, -1, 0, 0
    best_state = None
    curve = []
    for ep in range(args.max_epochs):
        t0 = time.time()
        perm = torch.randperm(len(tr), generator=g).numpy()
        tot, n = 0.0, 0
        head.train()
        drop.train()
        for i in range(0, len(tr), args.batch):
            bi = perm[i:i + args.batch]
            if len(bi) < 2:
                continue
            h = Etr[bi] if frozen else encode(tr[bi], True)
            loss = ((head(drop(h)) - Ytr[bi]) ** 2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for gg in groups for p in gg["params"]], 2.0)
            w = min(1.0, (step + 1) / args.warmup_steps)
            for pg, lr in zip(opt.param_groups, base_lrs):
                pg["lr"] = lr * w
            opt.step()
            step += 1
            tot += loss.item() * len(bi)
            n += len(bi)
        v = ((predict_val() - Yva) ** 2).mean().item()
        if not math.isfinite(v):
            raise RuntimeError(f"non-finite val MSE at epoch {ep}")
        curve.append(dict(epoch=ep + 1, train_loss=tot / n, val_mse=v, seconds=round(time.time() - t0, 2)))
        print(f"ep {ep + 1:3d} train {tot / n:.4f} val {v:.4f} ({time.time() - t0:.1f}s)", flush=True)
        if v < best - 1e-5:
            best, best_ep, bad = v, ep + 1, 0
            best_state = {"head": {k: x.detach().cpu().clone() for k, x in head.state_dict().items()}}
            if not frozen:
                best_state["net"] = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    pd.DataFrame(curve).to_csv(out / "curve.tsv", sep="\t", index=False)
    head.load_state_dict(best_state["head"])
    if not frozen:
        net.load_state_dict(best_state["net"])
    Pv = predict_val().cpu().numpy() * ysd + ymu
    np.save(out / "val_pred.npy", Pv.astype(np.float32))
    torch.save(best_state, out / "best.pt")
    info = dict(vars(args), best_val_mse=best, best_epoch=best_ep, epochs_run=len(curve), steps=step,
                n_trainable=int(n_trainable), n_train=len(tr), n_val=len(va), n_targets=T,
                seconds=round(time.time() - t_start, 1), gpu=torch.cuda.get_device_name(0),
                max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    json.dump(info, open(out / "run.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
