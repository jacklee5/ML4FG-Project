"""One-pass CpGPT-100M ("large") sample embeddings for the 873 TCGA-BRCA samples (runs on the GPU VM).

Follows CpGPT tutorials/quick_setup.ipynb: probe-level beta frame (rows = samples, columns = cg IDs,
NaN kept, no imputation) -> filter to vocab['input'] -> .arrow -> CpGPTDataSaver with
IlluminaMethylationProber + DNALLMEmbedder (DNA embeddings from the downloaded human dependencies
bundle; nothing recomputed) -> CpGPTDataModule -> CpGPTTrainer.predict(predict_mode="forward",
return_keys=["sample_embedding"]).

Settings: max_length=10000 (CpGPT-100M's trained value, paper Table 1), seed 42 (seed_everything and
the dataset's default rng seed), num_workers=0, batch_size=1, sorting_strategy from the large config
(sorted_chromosome), precision 16-mixed. The dataset draws a uniform random subset of max_length
features per sample from all features (NaN positions included; NaNs are masked by the model).

Layout (VM): ~/cpgpt/input/{beta.npy,probes.txt,samples.txt}, ~/cpgpt/dependencies/{model,human}
Outputs: ~/cpgpt/out/{cpgpt100m.npy, cpgpt100m_samples.txt, cpgpt100m_settings.json,
         cpgpt100m_sanity.json}; also copied to ~/cpgpt/main_exp/reps/ for heads.py.
"""
import json
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", FutureWarning)
H = Path(os.environ.get("CPGPT_HOME", Path.home() / "cpgpt"))
DEP = H / "dependencies"
HUMAN = DEP / "human"
INP = H / "input"
WORK = H / "work"
OUT = H / "out"
WORK.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
SEED = 42
MAX_LENGTH = 10_000
ARROW = WORK / "tcga_brca_450k.arrow"
PROCESSED = WORK / "processed"
info = {}
t_all = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


import torch  # noqa: E402
from lightning.pytorch import seed_everything  # noqa: E402

from cpgpt.data.components.cpgpt_datasaver import CpGPTDataSaver  # noqa: E402
from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder  # noqa: E402
from cpgpt.data.components.illumina_methylation_prober import IlluminaMethylationProber  # noqa: E402
from cpgpt.data.cpgpt_datamodule import CpGPTDataModule  # noqa: E402
from cpgpt.infer.cpgpt_inferencer import CpGPTInferencer  # noqa: E402
from cpgpt.trainer.cpgpt_trainer import CpGPTTrainer  # noqa: E402
import cpgpt  # noqa: E402

seed_everything(SEED, workers=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

inferencer = CpGPTInferencer(dependencies_dir=str(DEP), data_dir=str(WORK))
config = inferencer.load_cpgpt_config(str(DEP / "model" / "config" / "large.yaml"))
vocab = json.load(open(DEP / "model" / "vocab" / "large.json"))
species = "homo_sapiens"
dna_llm, ctx = config.data.dna_llm, int(config.data.dna_context_len)
sorting = config.data.sorting_strategy

# ---------------------------------------------------------------- input frame
samples = (INP / "samples.txt").read_text().split()
probes = np.array((INP / "probes.txt").read_text().split())
X = np.load(INP / "beta.npy", mmap_mode="r")
assert X.shape == (len(samples), len(probes)), (X.shape, len(samples), len(probes))
info["n_samples"] = len(samples)
info["n_probes_input_not_all_nan"] = int(len(probes))
in_vocab = np.isin(probes, np.array(list(vocab["input"])))
info["n_probes_in_vocab"] = int(in_vocab.sum())
log(f"probes: {len(probes)} not-all-NaN; {in_vocab.sum()} in vocab['input'] ({len(vocab['input'])} vocab size)")

embedder = DNALLMEmbedder(dependencies_dir=str(HUMAN))
prober = IlluminaMethylationProber(dependencies_dir=str(HUMAN), embedder=embedder)

# Probes whose genomic location has no precomputed DNA embedding would raise a KeyError in the
# dataset (it never recomputes); check up front and drop them (count recorded).
pmap = prober.illumina_metadata_dict[species]
ens = embedder.ensembl_metadata_dict[species]
emb_index = ens[dna_llm][ctx]
chrom_vocab, rev = ens["vocab"], ens["reverse_vocab"]


def has_embedding(p):
    loc = pmap.get(p)
    if loc is None:
        return False
    c, pos = loc.replace("chr", "").split(":")
    if c not in chrom_vocab:
        return False
    return f"{rev[chrom_vocab[c]]}:{int(pos)}" in emb_index


keep = in_vocab.copy()
keep[keep] = [has_embedding(p) for p in probes[keep]]
info["n_probes_in_vocab_with_location_and_dna_embedding"] = int(keep.sum())
log(f"{keep.sum()} probes kept (in vocab, mapped to a location with a precomputed DNA embedding)")
Xk = np.asarray(X[:, keep], dtype=np.float32)
info["nan_fraction_kept"] = float(np.isnan(Xk).mean())
if not ARROW.exists():
    df = pd.DataFrame(Xk, columns=probes[keep])
    df.insert(0, "sample_id", samples)   # first column = index (the datasaver sets it as index)
    df.to_feather(ARROW)
    del df
del Xk

# ---------------------------------------------------------------- CpGPT data pipeline
t0 = time.time()
saver = CpGPTDataSaver(data_paths=str(ARROW), processed_dir=str(PROCESSED))
saver.process_files(prober, embedder)
info["datasaver_seconds"] = round(time.time() - t0, 1)
dsets = [d for d in PROCESSED.iterdir() if d.is_dir()]
assert len(dsets) == 1, dsets
obs = [str(s) for s in np.load(dsets[0] / "obs_names.npy", allow_pickle=True)]
shape = tuple(int(v) for v in np.load(dsets[0] / "X_shape.npy", allow_pickle=True))
info["processed_shape"] = shape
log(f"processed: {shape}; obs order matches samples.txt: {obs == samples}")
assert sorted(obs) == sorted(samples)

model = inferencer.load_cpgpt_model(config, model_ckpt_path=str(DEP / "model" / "weights" / "large.ckpt"),
                                    strict_load=True)
n_params = sum(p.numel() for p in model.net.parameters()) if hasattr(model, "net") else \
    sum(p.numel() for p in model.parameters())
info["n_params"] = int(n_params)
info["d_embedding"] = int(config.model.net.d_embedding)
info["n_layers"] = int(config.model.net.n_layers)
log(f"model params {n_params/1e6:.1f}M, d_embedding {info['d_embedding']}, layers {info['n_layers']}")
assert 95e6 < n_params < 110e6 and info["d_embedding"] == 512, "not the CpGPT-100M checkpoint"

dm = CpGPTDataModule(predict_dir=str(PROCESSED), dependencies_dir=str(HUMAN), batch_size=1,
                     num_workers=0, max_length=MAX_LENGTH, dna_llm=dna_llm, dna_context_len=ctx,
                     sorting_strategy=sorting, pin_memory=False)
trainer = CpGPTTrainer(precision="16-mixed")
t0 = time.time()
pred = trainer.predict(model=model, datamodule=dm, predict_mode="forward", return_keys=["sample_embedding"])
torch.cuda.synchronize()
info["embed_seconds"] = round(time.time() - t0, 1)
E = pred["sample_embedding"].float().cpu().numpy()
log(f"embeddings {E.shape} in {info['embed_seconds']}s")
assert E.shape[0] == len(obs)
# reorder to samples.txt (= main_exp/data/samples.csv) order
pos = {s: i for i, s in enumerate(obs)}
E = E[[pos[s] for s in samples]].astype(np.float32)
np.save(OUT / "cpgpt100m.npy", E)
(OUT / "cpgpt100m_samples.txt").write_text("\n".join(samples) + "\n")

# ---------------------------------------------------------------- sanity checks
from scipy.stats import rankdata  # noqa: E402


def roc_auc_score(y, x):
    r = rankdata(x)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


normal = np.array([s.split("-")[3][:2] == "11" for s in samples])
Z = (E - E.mean(0)) / (E.std(0) + 1e-8)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
pc1 = U[:, 0] * S[0]
auc = roc_auc_score(normal, pc1)
sanity = dict(shape=list(E.shape), finite=bool(np.isfinite(E).all()), n_constant_dims=int((E.std(0) < 1e-8).sum()),
              mean_dim_std=float(E.std(0).mean()), mean_pairwise_row_corr=float(np.corrcoef(E).mean()),
              pc1_var_explained=float(S[0] ** 2 / (S ** 2).sum()), n_normal=int(normal.sum()),
              auc_pc1_normal_vs_tumor=float(max(auc, 1 - auc)))
log("sanity", sanity)
gpu = torch.cuda.get_device_name(0)
info.update(dict(model="CpGPT-100M (large.ckpt, lucascamillomd/cpgpt-models)", cpgpt_version=getattr(cpgpt, "__version__", "?"),
                 torch=torch.__version__, gpu=gpu, max_length=MAX_LENGTH, config_max_length=int(config.data.max_length),
                 seed=SEED, num_workers=0, batch_size=1, sorting_strategy=sorting, precision="16-mixed",
                 predict_mode="forward", return_keys=["sample_embedding"], dna_llm=dna_llm, dna_context_len=ctx,
                 sample_embedding_method=str(config.model.net.get("sample_embedding_method", "?")),
                 total_seconds=round(time.time() - t_all, 1)))
json.dump(info, open(OUT / "cpgpt100m_settings.json", "w"), indent=1)
json.dump(sanity, open(OUT / "cpgpt100m_sanity.json", "w"), indent=1)
reps = H / "main_exp" / "reps"
reps.mkdir(parents=True, exist_ok=True)
shutil.copy(OUT / "cpgpt100m.npy", reps / "cpgpt100m.npy")
log("done", info)
