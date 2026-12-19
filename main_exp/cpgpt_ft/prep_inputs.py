"""Step 2 of the CpG input selection + fixed CpGPT2M input tensors (runs on the GPU VM).

Takes cpgpt_ft/cpg_candidates.tsv (window-union probes ranked by TRAIN beta variance, from
select_cpgs.py), keeps probes CpGPT can use (in CpGPT2M's vocab['input'] AND mapped by the Illumina
prober to a location with a precomputed DNA embedding, same check as cpgpt/embed_cpgpt.py), and takes
the top 5,000 in variance order. Then runs the library's own data path once
(CpGPTDataSaver -> CpGPTDataset, max_length = 5000, sorting_strategy = "original") and checks that
every one of the 873 samples comes back with the same 5,000 loci (n_features <= max_length, so the
dataset's random subsampling branch is never taken). The loci are then put in ONE fixed order
(chromosome index, position) -- CpGPT's "sorted_chromosome" order without its per-item random
chromosome shuffle -- so the input is identical for every sample and every pass.

Outputs (~/cpgpt/ft/): inputs.pt  {meth (873 x 5000 beta, NaN = missing, samples.csv order),
  dna_embeddings (5000 x 1024), chroms, positions, probes (list), samples (list)}
  cpgs_5000.tsv (rank, probe, chr, pos, train_var_beta, ...), prep_info.json
"""
import gzip
import json
import os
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
FT = H / "ft"
WORK = FT / "work"
WORK.mkdir(parents=True, exist_ok=True)
CODE = H / "main_exp" / "cpgpt_ft"
N_CPG = 5000
info = {}

import torch  # noqa: E402
from cpgpt.data.components.cpgpt_datasaver import CpGPTDataSaver  # noqa: E402
from cpgpt.data.components.cpgpt_dataset import CpGPTDataset  # noqa: E402
from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder  # noqa: E402
from cpgpt.data.components.illumina_methylation_prober import IlluminaMethylationProber  # noqa: E402
from cpgpt.infer.cpgpt_inferencer import CpGPTInferencer  # noqa: E402

inferencer = CpGPTInferencer(dependencies_dir=str(DEP), data_dir=str(WORK))
config = inferencer.load_cpgpt_config(str(DEP / "model" / "config" / "small.yaml"))
vocab = set(json.load(open(DEP / "model" / "vocab" / "small.json"))["input"])
species = "homo_sapiens"
dna_llm, ctx = config.data.dna_llm, int(config.data.dna_context_len)
info.update(config_max_length=int(config.data.max_length), config_sorting=str(config.data.sorting_strategy),
            dna_llm=dna_llm, dna_context_len=ctx, vocab_input_size=len(vocab))

embedder = DNALLMEmbedder(dependencies_dir=str(HUMAN))
prober = IlluminaMethylationProber(dependencies_dir=str(HUMAN), embedder=embedder)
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


# vocab overlap of the whole window union
with gzip.open(CODE / "window_union_probes.txt.gz", "rt") as f:
    union = f.read().split()
u_voc = [p in vocab for p in union]
info["window_union_size"] = len(union)
info["window_union_in_vocab"] = int(sum(u_voc))
info["window_union_in_vocab_with_dna_embedding"] = int(sum(has_embedding(p) for p, v in zip(union, u_voc) if v))

cand = pd.read_csv(CODE / "cpg_candidates.tsv", sep="\t")
cand["rank_in_union"] = np.arange(1, len(cand) + 1)
cand["in_vocab"] = cand.probe.isin(vocab)
cand["has_dna_embedding"] = [bool(v) and has_embedding(p) for p, v in zip(cand.probe, cand.in_vocab)]
usable = cand[cand.in_vocab & cand.has_dna_embedding]
sel = usable.head(N_CPG).copy()
assert len(sel) == N_CPG
info["candidates_scanned_to_reach_5000"] = int(sel.rank_in_union.iloc[-1])
info["candidates_excluded_before_5000"] = int(sel.rank_in_union.iloc[-1] - N_CPG)
info["train_var_beta_max"] = float(sel.train_var_beta.max())
info["train_var_beta_min"] = float(sel.train_var_beta.min())

# beta matrix for the 5,000 (raw Xena betas, NaN kept) in samples order
samples = (INP / "samples.txt").read_text().split()
probes = np.array((INP / "probes.txt").read_text().split())
col = pd.Series(np.arange(len(probes)), index=probes)
X = np.load(INP / "beta.npy", mmap_mode="r")
idx = col[sel.probe].values
o = np.argsort(idx)
B = np.empty((len(samples), N_CPG), np.float32)
B[:, o] = X[:, idx[o]]
info["nan_fraction"] = float(np.isnan(B).mean())
info["n_cpgs_with_any_nan"] = int(np.isnan(B).any(0).sum())

arrow = WORK / "brca_5000.arrow"
df = pd.DataFrame(B, columns=sel.probe.values)
df.insert(0, "sample_id", samples)
df.to_feather(arrow)
proc = WORK / "processed"
t0 = time.time()
saver = CpGPTDataSaver(data_paths=str(arrow), processed_dir=str(proc))
saver.process_files(prober, embedder)
info["datasaver_seconds"] = round(time.time() - t0, 1)
dsets = [d for d in proc.iterdir() if d.is_dir()]
assert len(dsets) == 1, dsets
obs = [str(s) for s in np.load(dsets[0] / "obs_names.npy", allow_pickle=True)]
var_names = np.load(dsets[0] / "var_names.npy", allow_pickle=True)
info["processed_shape"] = [int(v) for v in np.load(dsets[0] / "X_shape.npy", allow_pickle=True)]

ds = CpGPTDataset(embedder=embedder, processed_dir=str(proc), max_length=N_CPG, sorting_strategy="original",
                  dna_context_len=ctx, dna_llm=dna_llm)
pos_of = {s: i for i, s in enumerate(obs)}
ref = None
meth = np.empty((len(samples), N_CPG), np.float32)
for i, s in enumerate(samples):
    it = ds[pos_of[s]]
    assert it["meth"].shape[0] == N_CPG, it["meth"].shape
    key = (it["chroms"].numpy(), it["positions"].numpy())
    if ref is None:
        ref = key
        emb = it["dna_embeddings"].numpy().copy()
    else:
        assert (key[0] == ref[0]).all() and (key[1] == ref[1]).all(), f"loci differ for {s}"
        if i < 20:
            assert np.array_equal(emb, it["dna_embeddings"].numpy())
    meth[i] = it["meth"].numpy()
info["dataset_items_identical_loci"] = True
chroms, positions = ref
# fixed order: chromosome index, then position
order = np.lexsort((positions, chroms))
meth, emb, chroms, positions = meth[:, order], emb[order], chroms[order], positions[order]
# map loci back to probe ids (prober location) to record the list in input order
loc2probe = {}
for p in sel.probe:
    c, ps = pmap[p].replace("chr", "").split(":")
    loc2probe[(chrom_vocab[c], int(ps))] = p
in_probes = [loc2probe[(int(c), int(p))] for c, p in zip(chroms, positions)]
assert sorted(in_probes) == sorted(sel.probe)
# the dataset's meth must equal the raw betas for the same probes (NaN-aware)
B2 = B[:, [list(sel.probe).index(p) for p in in_probes]]
assert np.array_equal(np.isnan(B2), np.isnan(meth)) and np.allclose(np.nan_to_num(B2), np.nan_to_num(meth))
info["dataset_meth_equals_raw_beta"] = True
torch.save(dict(meth=torch.tensor(meth), dna_embeddings=torch.tensor(emb), chroms=torch.tensor(chroms),
                positions=torch.tensor(positions), probes=in_probes, samples=samples), FT / "inputs.pt")
out = sel.set_index("probe").loc[in_probes].reset_index()
out.insert(0, "input_index", np.arange(N_CPG))
out["chrom_index"] = chroms
out["cpgpt_position"] = positions
out.to_csv(FT / "cpgs_5000.tsv", sep="\t", index=False)
json.dump(info, open(FT / "prep_info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
