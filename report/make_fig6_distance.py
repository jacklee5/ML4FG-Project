"""Report figure: how each global model's advantage over the local elastic net changes with the
distance from a gene to its most expression-correlated CpG (binned). Reads pergene/tx_bins.tsv.
Run from main_exp/ (paths are relative to it): ../report/make_fig6_distance.py. Writes report/figs/."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
# per-bin mean R2 difference (global model minus elastic net), one row per bin and model
b = pd.read_csv('pergene/tx_bins.tsv', sep='\t')
b = b[b['var'] == 'dist_best']
order = ['<10 kb', '10-100 kb', '0.1-1 Mb', '1-3 Mb', '3-10 Mb']
p = b.pivot(index='bin', columns='outcome', values='mean').reindex(order)
n = b.pivot(index='bin', columns='outcome', values='n').reindex(order).iloc[:, 0].astype(int)
# one line per global model; below zero = the elastic net is better
fig, ax = plt.subplots(figsize=(6.2, 3.6))
series = [('pc500_minus_enet', '500 principal components', '#1f4e79', 'o'),
          ('mgpt_minus_enet',  'MethylGPT factor scores',  '#c1663f', 's'),
          ('ft_minus_enet',    'CpGPT2M fine-tuned',       '#6b7f3a', '^')]
x = np.arange(len(order))
for col, lab, c, mk in series:
    ax.plot(x, p[col], marker=mk, color=c, lw=2, ms=6, label=lab)
ax.axhline(0, color='0.35', lw=1, ls='--')
ax.set_xticks(x)
ax.set_xticklabels([f"{o}\n(n={v:,})" for o, v in zip(order, n)], fontsize=8)
ax.set_ylabel('Mean $R^2$ minus local elastic net', fontsize=9)
ax.set_xlabel('Distance from gene to its most expression-correlated CpG', fontsize=9)
ax.tick_params(labelsize=8)
ax.annotate('global model better', xy=(3.55, 0.012), fontsize=7.5, color='0.4', ha='left')
ax.annotate('local model better', xy=(3.55, -0.022), fontsize=7.5, color='0.4', ha='left')
ax.legend(fontsize=8, frameon=False, loc='lower right')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(f'../report/figs/fig6_distance.{ext}', dpi=200, bbox_inches='tight')
print(p[[c for c, _, _, _ in series]].round(3).to_string())
print('\nwrote ../report/figs/fig6_distance.png')
