"""Control for the X-chromosome result: match each chrX gene to an autosomal gene with a similar
number of window probes and distance to its best CpG (nearest neighbour, no replacement), then
check how much of the global-vs-local gap remains. Run from main_exp/."""
import numpy as np, pandas as pd
# gene features (train samples only) joined with per-gene test R2 of every model
f = pd.read_csv('pergene/features.tsv', sep='\t').drop_duplicates(subset='gene', keep='first')
g = pd.read_csv('compare/per_gene_r2.tsv', sep='\t')
d = f.merge(g, on='gene', how='inner')
cols = {c.lower(): c for c in d.columns}
enet = cols.get('enet'); pc = ['all_train_pc500:ridge']
mg = ['mgpt_factors:ridge']
pc, mg = pc[0], mg[0]
d = d.dropna(subset=[enet, pc, mg, 'n_window', 'dist_best'])
X = d[d.chr == 'chrX']; A = d[~d.chr.isin(['chrX','chrY'])].copy()
print(f"chrX genes {len(X)}  autosomal {len(A)}")
print(f"chrX median window probes {X.n_window.median():.0f}, autosomal {A.n_window.median():.0f}")
print(f"chrX median dist_best {X.dist_best.median():.3g}, autosomal {A.dist_best.median():.3g}")

# nearest-neighbour match on log window probes + log distance, without replacement
def z(s, ref): 
    v = np.log10(np.asarray(s, float) + 1.0); r = np.log10(np.asarray(ref, float) + 1.0)
    return (v - r.mean()) / r.std()
Xk = np.c_[z(X.n_window, A.n_window), z(X.dist_best, A.dist_best)]
Ak = np.c_[z(A.n_window, A.n_window), z(A.dist_best, A.dist_best)]
used = np.zeros(len(A), bool); idx = []
order = np.random.RandomState(0).permutation(len(X))
for i in order:
    dist = ((Ak - Xk[i])**2).sum(1); dist[used] = np.inf
    j = int(dist.argmin()); used[j] = True; idx.append(j)
M = A.iloc[idx]
print(f"\nmatched autosomal set: n={len(M)}  median window {M.n_window.median():.0f}  median dist {M.dist_best.median():.3g}")
for name, s in [('chrX', X), ('matched autosomes', M), ('all autosomes', A)]:
    print(f"  {name:20s} enet {s[enet].mean():.3f}  pc500 {s[pc].mean():.3f}  mgpt {s[mg].mean():.3f}"
          f"   pc-enet {s[pc].mean()-s[enet].mean():+.3f}  mgpt-enet {s[mg].mean()-s[enet].mean():+.3f}")
