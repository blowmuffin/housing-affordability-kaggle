"""Renders the paper's figures as PNG/SVG files for PAPER.md.
Input: paper/stats.json (computed from oof/*.npy, data/ and the run log). Run: python paper/make_figures.py"""
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
OUT = P / 'fig'; OUT.mkdir(exist_ok=True)
D = json.load(open(P / 'stats.json', encoding='utf-8'))
BLUE, MAG, GREY, INK, RULE = '#2d5bb0', '#d0105a', '#8a90a6', '#151a2e', '#d8dce8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': RULE, 'axes.labelcolor': INK,
                     'xtick.color': '#586078', 'ytick.color': '#586078', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': RULE, 'grid.linewidth': .7, 'axes.axisbelow': True, 'figure.dpi': 110,
                     'savefig.dpi': 170, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig)


# Fig. 2: target and month-to-month change
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(np.arange(0, 100, 5) + 2.5, D['y_hist'], width=4.4, color=BLUE)
ax[0].set(xlabel='June affordability (%)', ylabel='ZIP codes', title='(a) Target, 5-point bins'); ax[0].grid(axis='x', visible=False)
k = sorted(int(x) for x in D['dy_hist']); v = [D['dy_hist'][str(i)] for i in k]
ax[1].bar(k, v, color=[MAG if i == 0 else BLUE for i in k], width=.8)
ax[1].set_xticks(k, ['≤−6' if i == -6 else '≥6' if i == 6 else f'{i:+d}' if i else '0' for i in k])
ax[1].set(xlabel='June − May (points)', title='(b) Month-to-month change'); ax[1].grid(axis='x', visible=False)
save(fig, 'fig02_target_change.png')

# Fig. 3: correlations
names = {'SampleSize': 'Sample size', 'RentIndex': 'Rent index', 'AnnualMedianHouseholdIncome': 'Median income', 'OwnerPercent': 'Owner share',
         'RenterPercent': 'Renter share', 'MedianHomeLengthofResidence': 'Years at residence', 'AvgNumberofChildren': 'Children per household',
         'AvgNumberofAdults': 'Adults per household', 'AvgHouseholdSize': 'Household size', 'AvgGenerationsinHousehold': 'Generations',
         'YoungAdultinHouseholdPercent': 'Young-adult share', 'SeniorAdultinHouseholdPercent': 'Senior share', 'rent_to_income': 'Rent ÷ income'}
c = sorted(D['corr'].items(), key=lambda t: abs(t[1]))
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh([names[a] for a, _ in c], [b for _, b in c], color=[MAG if b < 0 else BLUE for _, b in c])
ax.axvline(0, color=INK, lw=.8); ax.set(xlabel='Pearson correlation with June target', xlim=(-.65, .65)); ax.grid(axis='y', visible=False)
for i, (_, b) in enumerate(c): ax.text(b + (.015 if b >= 0 else -.015), i, f'{b:+.2f}'.replace('-', '−'), va='center', ha='left' if b >= 0 else 'right', fontsize=9)
save(fig, 'fig03_correlations.png')

# Fig. 4: label density
fig, ax = plt.subplots(figsize=(7, 1.9))
ax.barh(['Test (new ZIPs)', '10-fold CV (final)', '5-fold CV'], [80, 72, 64], color=[MAG, BLUE, GREY])
for i, x in enumerate([80, 72, 64]): ax.text(x + 1, i, f'{x}%', va='center')
ax.set(xlim=(0, 100), xlabel='share of ZIP codes with a visible label'); ax.grid(axis='y', visible=False)
save(fig, 'fig04_density.png')

# Fig. 5: drift probes
DR = [('no drift (×1.000)', 8.360, 8.131), ('×0.995', 8.336, 8.110), ('×0.987', 8.315, 8.094), ('×0.984, seen + new', 8.309, 8.067),
      ('logit −0.042', 8.295, 8.054), ('logit −0.055', 8.295, 8.057)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
y = np.arange(len(DR))[::-1]
for j, (col, nm, lim) in enumerate([(BLUE, 'public score', (8.28, 8.37)), (MAG, 'private score', (8.04, 8.14))]):
    vals = [d[1 + j] for d in DR]; ax[j].scatter(vals, y, s=60, color=col, zorder=3)
    for vv, yy in zip(vals, y): ax[j].text(vv + .003, yy, f'{vv:.3f}', va='center', fontsize=9)
    ax[j].set(xlim=lim, title=nm); ax[j].grid(axis='y', visible=False)
ax[0].set_yticks(y, [d[0] for d in DR])
save(fig, 'fig05_drift.png')

# Fig. 7: strength vs weight
lab = {'t_free': 'TabPFN v2', 'n_lab250': 'Attention + labels', 'n_e250': 'Attention', 'n_w64nd': 'Attention, dropout', 'n_emb250': 'Attention + embeddings',
       'l_xs_bl': 'LightGBM', 'n_w128e250': 'Attention, narrow'}
ordk = sorted(D['weights'], key=lambda k: D['weights'][k])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
ax[0].barh([lab[k] for k in ordk], [D['member_cv'][k] for k in ordk], color=BLUE); ax[0].set(xlim=(9.5, 11.8), title='single-model RMSE (lower is better)')
ax[1].barh([lab[k] for k in ordk], [D['weights'][k] for k in ordk], color=MAG); ax[1].set(xlim=(0, .3), title='blend weight')
for a in ax: a.grid(axis='y', visible=False)
for i, k in enumerate(ordk):
    ax[0].text(D['member_cv'][k] + .02, i, f"{D['member_cv'][k]:.2f}", va='center', fontsize=9); ax[1].text(D['weights'][k] + .004, i, f"{D['weights'][k]:.2f}", va='center', fontsize=9)
save(fig, 'fig07_strength_weight.png')

# Fig. 8: residual correlation
short = {'l_xs_bl': 'LGB', 'n_e250': 'Att', 'n_emb250': 'Att+emb', 'n_w128e250': 'Att w128', 'n_w64nd': 'Att w64', 'n_lab250': 'Att+lab', 't_free': 'TabPFN'}
M = np.array(D['res_corr']); n = len(M); Mm = M.copy(); np.fill_diagonal(Mm, np.nan)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
from matplotlib.colors import LinearSegmentedColormap
im = ax.imshow(Mm, cmap=LinearSegmentedColormap.from_list('m', ['#eef1f8', MAG]), vmin=.7, vmax=1)
ax.set_xticks(range(n), [short[m] for m in D['members']], rotation=35, ha='right'); ax.set_yticks(range(n), [short[m] for m in D['members']]); ax.grid(False)
for i in range(n):
    for j in range(n):
        if i != j: ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=9, color='white' if M[i, j] > .87 else INK)
for s in ax.spines.values(): s.set_visible(False)
save(fig, 'fig08_error_correlation.png')

# Fig. 9: submissions over time
SB = [('base0', 10.938, 10.440), ('blend1', 9.568, 8.951), ('blend2', 8.906, 8.478), ('blend3', 8.835, 8.478), ('blend4', 8.746, 8.385), ('blend7', 8.759, 8.397),
      ('blend8', 8.352, 8.143), ('blend9', 8.350, 8.146), ('blend11', 8.336, 8.110), ('blend11_lgt', 8.295, 8.054), ('blend17', 8.336, 8.085),
      ('blend18p', 8.362, 8.084), ('blend19_tb', 8.277, 7.999)]
fig, ax = plt.subplots(figsize=(10, 3.8)); x = np.arange(len(SB))
ax.plot(x, [s[1] for s in SB], '-o', color=BLUE, label='public', ms=5); ax.plot(x, [s[2] for s in SB], '-o', color=MAG, label='private', ms=5)
ax.annotate('7.999', (x[-1], 7.999), xytext=(-8, -16), textcoords='offset points', ha='right', color=MAG, fontweight='bold')
ax.set_xticks(x, [s[0] for s in SB], rotation=35, ha='right'); ax.set(ylabel='score (lower is better)', ylim=(7.8, 11.1)); ax.legend(frameon=False)
save(fig, 'fig09_submissions.png')

# Fig. 10: public vs private (19 best)
PP = [(7.999, 8.277), (8.055, 8.283), (8.071, 8.356), (8.051, 8.311), (8.089, 8.371), (8.084, 8.362), (8.085, 8.336), (8.057, 8.295), (8.092, 8.325),
      (8.054, 8.295), (8.086, 8.357), (8.067, 8.309), (8.094, 8.315), (8.131, 8.360), (8.109, 8.338), (8.107, 8.339), (8.110, 8.336), (8.146, 8.350), (8.143, 8.352)]
fig, ax = plt.subplots(figsize=(5.2, 4))
ax.scatter([p[1] for p in PP[1:]], [p[0] for p in PP[1:]], color=BLUE, alpha=.8); ax.scatter([PP[0][1]], [PP[0][0]], color=MAG, s=80, zorder=3)
ax.annotate('final, 7.999', (PP[0][1], PP[0][0]), xytext=(8, -2), textcoords='offset points', color=MAG, fontweight='bold')
ax.set(xlabel='public score', ylabel='private score', title='19 best submissions')
save(fig, 'fig10_public_private.png')

# Fig. 11: leaderboard distribution
fig, ax = plt.subplots(figsize=(7, 3.4)); bins = np.arange(3, 16.5, .5)
cnt, _ = np.histogram(np.clip(D['lb_scores'], 3, 15.99), bins=bins)
ax.bar(bins[:-1] + .25, cnt, width=.44, color=[MAG if b == 8 else BLUE for b in bins[:-1]])
ax.axvline(8.277, color=MAG, ls='--', lw=1.2); ax.text(8.45, max(cnt) * .93, 'ours 8.277 (public)', color=MAG, fontweight='bold')
ax.set(xlabel='final public score (values above 16 shown at 16)', ylabel='teams'); ax.grid(axis='x', visible=False)
save(fig, 'fig11_leaderboard.png')

# Fig. 12–14: error anatomy
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
bs = D['by_size']; ax[0].barh([f"{r['lo']:,}–{r['hi']:,}" for r in bs][::-1], [r['rmse'] for r in bs][::-1], color=[MAG if r['oct'] == 1 else BLUE for r in bs][::-1])
ax[0].set(title='(a) by household sample size', xlabel='RMSE', xlim=(0, 14.5))
bg = D['by_gap']; ax[1].barh([f"{r['gap']} ({r['n']:,})" for r in bg][::-1], [r['rmse'] for r in bg][::-1], color=BLUE)
ax[1].set(title='(b) by ZIP distance to nearest label', xlabel='RMSE', xlim=(0, 14.5))
st = D['by_state']; sel = st[:6] + st[-6:]
ax[2].barh([f"{r['s']} ({r['n']})" for r in sel][::-1], [r['rmse'] for r in sel][::-1], color=([BLUE] * 6 + [MAG] * 6)[::-1])
ax[2].set(title='(c) six easiest and six hardest states', xlabel='RMSE', xlim=(0, 14.5))
for a in ax:
    a.grid(axis='y', visible=False)
    for p in a.patches: a.text(p.get_width() + .2, p.get_y() + p.get_height() / 2, f'{p.get_width():.1f}', va='center', fontsize=8.5)
fig.tight_layout(); save(fig, 'fig12_error_anatomy.png')

# Fig. 15: calibration
s = np.array(D['scatter']); cal = D['calib']
fig, ax = plt.subplots(figsize=(4.8, 4.6))
ax.scatter(s[:, 0], s[:, 1], s=6, alpha=.35, color=BLUE); ax.plot([0, 100], [0, 100], ls='--', color=GREY, lw=1)
ax.scatter([c['pred'] for c in cal], [c['true'] for c in cal], s=45, color=MAG, zorder=3, label='decile means')
ax.set(xlim=(0, 100), ylim=(0, 100), xlabel='prediction', ylabel='truth'); ax.legend(frameon=False, loc='upper left')
save(fig, 'fig15_calibration.png')

# Fig. 1 and 6: export the hand-drawn SVG diagrams from paper/index.html with fixed colours
html = (P / 'index.html').read_text(encoding='utf-8')
svgs = re.findall(r'<svg[^>]*viewBox="0 0 (\d+) (\d+)"[^>]*>.*?</svg>', html, flags=re.S)
blocks = re.findall(r'(<svg[^>]*viewBox="0 0 \d+ \d+"[^>]*>.*?</svg>)', html, flags=re.S)
hero, nbr = blocks[0], blocks[1]
nb = [(-470, 52), (-395, 41), (-300, 47), (-210, 38), (-140, 55), (-65, 44), (45, 49), (110, 36), (190, 58), (280, 43), (360, 61), (455, 40)]
dots = ''.join(f'<circle cx="{560 + dx}" cy="78" r="7" fill="none" stroke="currentColor" stroke-width="1.6"/><text x="{560 + dx}" y="62" text-anchor="middle" font-size="12">{yv}</text>' for dx, yv in nb)


def standalone(svg, bg, ink):
    svg = re.sub(r'<svg([^>]*?)(class="d")?([^>]*?)style="[^"]*"', r'<svg\1\3', svg)
    svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    w, h = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups()
    svg = re.sub(r'(<svg[^>]*>)', rf'\1<rect width="{w}" height="{h}" fill="{bg}"/>', svg, count=1)
    return svg.replace('currentColor', ink).replace('var(--acc)', MAG).replace('#ff6fa3', '#ff6fa3')


(OUT / 'fig01_pipeline.svg').write_text(standalone(hero, '#0b1f4b', '#ffffff'), encoding='utf-8')
(OUT / 'fig06_attention.svg').write_text(standalone(nbr.replace('<g id="nb"></g>', f'<g>{dots}</g>'), '#ffffff', INK), encoding='utf-8')
print(sorted(p.name for p in OUT.iterdir()))
