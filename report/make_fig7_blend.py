"""Report figure: test R2 of blending the elastic net with each global model, as a function of the
blend weight w (0 = elastic net only, 1 = global model only). Dots mark the weight chosen on
validation. Reads compare/ensemble_curve.tsv and compare/ensemble.tsv. Run from main_exp/."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
# blend curves (test R2 for every w) and the validation-chosen weights
c = pd.read_csv('compare/ensemble_curve.tsv', sep='\t')
e = pd.read_csv('compare/ensemble.tsv', sep='\t')
sel = {r.other: float(str(r.setting).replace('w=', ''))
       for r in e[e.blend == 'global'].itertuples() if str(r.setting).startswith('w=')}
fig, ax = plt.subplots(figsize=(6.2, 3.6))
spec = [('pc500', '500 principal components', '#1f4e79', 'o', (0, 9), 'center'),
        ('mgpt',  'MethylGPT factor scores',  '#c1663f', 's', (0, -15), 'center'),
        ('ft',    'CpGPT2M fine-tuned',       '#6b7f3a', '^', None, 'center')]
enet = float(c[(c.other == 'pc500') & (c.w == 0)].test_mean_r2.iloc[0])
for key, lab, col, mk, off, ha in spec:
    d = c[c.other == key].sort_values('w')
    ax.plot(d.w, d.test_mean_r2, color=col, lw=2, label=lab)
    w = sel.get(key)
    if w is not None:
        row = d.iloc[(d.w - w).abs().argmin()]
        ax.plot(row.w, row.test_mean_r2, mk, color=col, ms=8, mec='white', mew=1.2, zorder=5)
        if off is not None:
            ax.annotate(f'{row.test_mean_r2:.3f}', xy=(row.w, row.test_mean_r2),
                        xytext=off, textcoords='offset points',
                        ha=ha, fontsize=8, color=col, weight='bold')
ax.axhline(enet, color='0.35', lw=1, ls='--')
ax.text(0.99, enet - 0.012, f'geneEXPLORE elastic net alone, {enet:.3f}',
        ha='right', fontsize=8, color='0.35')
ax.set_xlabel('Weight on the global model (0 = elastic net alone, 1 = global alone)', fontsize=9)
ax.set_ylabel('Mean test $R^2$', fontsize=9)
ax.tick_params(labelsize=8)
ax.legend(fontsize=8, frameon=False, loc='lower left')
ax.set_xlim(0, 1)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(f'../report/figs/fig7_blend.{ext}', dpi=200, bbox_inches='tight')
print('selected weights:', sel, ' enet alone:', round(enet, 4))
