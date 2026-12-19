"""Test predictions and scoring for the CpGPT2M fine-tuning runs.

  predict RUN_DIR...   (VM, GPU) load best.pt of each run (selected on val beforehand) and write
                       test_pred.npy (test rows of samples.csv, original units). Run ONLY for final models.
  score --name NAME --head HEAD RUN_DIR...   (laptop) average val/test predictions over the given runs
                       (seed ensemble if > 1) and write results_cpgpt/NAME/{HEAD_per_target.tsv, summary.tsv}
                       in heads.py's format (same metrics, same multi-row rule: per gene keep the row with
                       the higher VAL pearson2).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def predict(run_dirs):
    import torch
    import torch.nn as nn
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ft_cpgpt as F
    for rd in map(Path, run_dirs):
        a = json.load(open(rd / "run.json"))
        inp = torch.load(F.FT / "inputs.pt")
        samples = pd.read_csv(F.DATA / "samples.csv")
        te = np.flatnonzero(samples["split"].values == "test")
        net, _ = F.load_net(a["head"])
        net.to("cuda")
        st = torch.load(rd / "best.pt")
        if "net" in st:
            net.load_state_dict(st["net"])
        net.eval()
        T = a["n_targets"]
        head = nn.Linear(net.d_embedding, T) if a["head"] == "linear" else F.CondHead(net, T, net.d_embedding)
        head.load_state_dict(st["head"])
        head.to("cuda").eval()
        meth = torch.nan_to_num(inp["meth"][te], nan=0.0).cuda()
        mask = torch.isnan(inp["meth"][te]).cuda()
        dna = inp["dna_embeddings"].cuda()[None]
        ch, po = inp["chroms"].long().cuda()[None], inp["positions"].long().cuda()[None]
        P = []
        with torch.no_grad():
            for i in range(0, len(te), 32):
                b = min(32, len(te) - i)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    seq = net.encode_sequence(dna).expand(b, -1, -1)
                    h = net.encode_sample(meth=meth[i:i + b], sequence_embeddings=seq, chroms=ch.expand(b, -1),
                                          positions=po.expand(b, -1), mask_na=mask[i:i + b])
                P.append(head(h.float()))
        P = torch.cat(P).cpu().numpy()
        DATA = F.DATA
        Y = np.fromfile(DATA / "Y.f32", dtype=np.float32).reshape(len(samples), T)
        tr = samples["split"].values == "train"
        ymu, ysd = Y[tr].mean(0), Y[tr].std(0)
        ysd[ysd < 1e-8] = 1.0
        np.save(rd / "test_pred.npy", (P * ysd + ymu).astype(np.float32))
        print(rd, "test_pred", P.shape, np.isfinite(P).all())


def score(name, head, run_dirs, out_root, info_extra=None):
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))
    from heads import cod, pearson2
    from mx_data import DATA, load_samples, load_targets, load_Y
    samples, tg = load_samples(), load_targets()
    Y = load_Y().astype(np.float64)
    split = samples["split"].values
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    te_pur = np.isfinite(samples["purity"].values[te])
    Pv = np.mean([np.load(Path(r) / "val_pred.npy") for r in run_dirs], 0).astype(np.float64)
    Pt = np.mean([np.load(Path(r) / "test_pred.npy") for r in run_dirs], 0).astype(np.float64)
    assert Pv.shape == (len(va), len(tg)) and Pt.shape == (len(te), len(tg))
    assert np.isfinite(Pv).all() and np.isfinite(Pt).all()
    gx = pd.read_csv(DATA / "genes.csv").set_index("gene")["geneEXPLORE_R2_10fold"]
    df = tg[["target", "gene", "n_rows"]].copy()
    df["lambda"] = np.nan
    df["val_pearson2"] = pearson2(Pv, Y[va])
    df["test_pearson2"] = pearson2(Pt, Y[te])
    df["test_cod"] = cod(Pt, Y[te])
    df["test_pearson2_pur"] = pearson2(Pt[te_pur], Y[te][te_pur])
    df["test_cod_pur"] = cod(Pt[te_pur], Y[te][te_pur])
    df["geneEXPLORE_R2_10fold"] = gx.reindex(df.gene).values
    best_row = df.groupby("gene")["val_pearson2"].transform("max")
    df["picked"] = (df["val_pearson2"] == best_row) & ~df.duplicated(["gene", "val_pearson2"])
    od = Path(out_root) / name
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / f"{head}_per_target.tsv", sep="\t", index=False, float_format="%.5g")
    g = df[df.picked]
    runs = [json.load(open(Path(r) / "run.json")) for r in run_dirs]
    info = dict(runs=[str(r) for r in run_dirs], settings=[{k: a[k] for k in ("mode", "head", "lr_enc", "lr_head", "wd",
                "head_dropout", "seed", "best_epoch", "best_val_mse")} for a in runs], **(info_extra or {}))
    row = dict(rep=name, head=head, d=128, n_genes=len(g), n_targets=len(df), n_train=len(tr), n_val=len(va),
               n_test=len(te), n_test_pur=int(te_pur.sum()), mean_pearson2=g.test_pearson2.mean(),
               median_pearson2=g.test_pearson2.median(), mean_cod=g.test_cod.mean(), median_cod=g.test_cod.median(),
               mean_pearson2_pur=g.test_pearson2_pur.mean(), median_pearson2_pur=g.test_pearson2_pur.median(),
               mean_cod_pur=g.test_cod_pur.mean(), seconds=round(sum(a["seconds"] for a in runs), 1),
               genes_spec="all", info=json.dumps(info))
    pd.DataFrame([row]).to_csv(od / "summary.tsv", sep="\t", index=False, float_format="%.5g")
    print({k: row[k] for k in ("rep", "head", "mean_pearson2", "median_pearson2", "mean_pearson2_pur",
                               "median_pearson2_pur", "mean_cod")})


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2:])
    elif sys.argv[1] == "score":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--name", required=True)
        ap.add_argument("--head", required=True)
        ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results_cpgpt"))
        ap.add_argument("runs", nargs="+")
        a = ap.parse_args()
        score(a.name, a.head, a.runs, a.out)
