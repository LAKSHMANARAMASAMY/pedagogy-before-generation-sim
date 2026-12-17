"""Regenerate Figs. 6-10 from results.json. Usage: python figs.py"""
import json, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r = json.load(open('results.json'))
N = 500
COL = {'A': '#4C6A92', 'B': '#D98C2B', 'C': '#2A9D8F'}
LAB = {'A': 'A Conventional', 'B': 'B LLM assistant', 'C': 'C Proposed'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, name):
    fig.tight_layout(); fig.savefig(name, dpi=220, format='jpg', pil_kwargs={'quality': 92}); plt.close(fig)

# Fig 6: mastery curves
fig, ax = plt.subplots(figsize=(6.0, 4.0))
for c in 'ABC':
    m = r['curves'][c]; s = r['curves_sd'][c]; x = range(1, len(m) + 1)
    ax.plot(x, m, color=COL[c], label=LAB[c], lw=1.8)
    ax.fill_between(x, [a - 1.96 * b / math.sqrt(N) for a, b in zip(m, s)], [a + 1.96 * b / math.sqrt(N) for a, b in zip(m, s)], color=COL[c], alpha=0.2, lw=0)
ax.set_xlabel('Instructional activities completed'); ax.set_ylabel('Mean true mastery (0–1)'); ax.legend(frameon=False)
save(fig, 'fig6_curves.jpg')

# Fig 7: outcomes
fig, axs = plt.subplots(1, 2, figsize=(6.6, 4.0), gridspec_kw={'width_ratios': [2, 1]})
d = r['desc']; w = 0.26
for j, c in enumerate('ABC'):
    vals = [d[c]['post'][0], d[c]['ret'][0]]; errs = [1.96 * d[c]['post'][1] / math.sqrt(N), 1.96 * d[c]['ret'][1] / math.sqrt(N)]
    xs = [i + (j - 1) * w for i in range(2)]
    b = axs[0].bar(xs, vals, w, yerr=errs, capsize=3, color=COL[c], label=LAB[c])
    axs[0].bar_label(b, fmt='%.1f', fontsize=8, padding=2)
axs[0].set_xticks([0, 1]); axs[0].set_xticklabels(['Post-test', 'Delayed retention']); axs[0].set_ylabel('Score (%)'); axs[0].set_ylim(0, 85)
axs[0].legend(frameon=False, fontsize=8, loc='upper right')
for j, c in enumerate('ABC'):
    b = axs[1].bar(j, d[c]['aut'][0], 0.6, yerr=1.96 * d[c]['aut'][1] / math.sqrt(N), capsize=3, color=COL[c])
    axs[1].bar_label(b, fmt='%.1f', fontsize=8, padding=2)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(['A', 'B', 'C']); axs[1].set_title('Autonomy index', fontsize=10); axs[1].set_ylim(0, 50)
save(fig, 'fig7_outcomes.jpg')

# Fig 8: terciles
fig, ax = plt.subplots(figsize=(6.0, 3.7))
for j, c in enumerate('ABC'):
    t = r['tercile'][c]; xs = [i + (j - 1) * w for i in range(3)]
    b = ax.bar(xs, [x[0] for x in t], w, yerr=[x[1] for x in t], capsize=3, color=COL[c], label=LAB[c])
    ax.bar_label(b, fmt='%.1f', fontsize=8, padding=2)
ax.set_xticks(range(3)); ax.set_xticklabels(['Low prior knowledge', 'Medium', 'High']); ax.set_ylabel('Post-test − pre-test (points)')
ax.legend(frameon=False, fontsize=8); ax.set_ylim(0, 55)
save(fig, 'fig8_terciles.jpg')

# Fig 9: ablation
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.7))
names = [('Full framework', None), ('− Decision rules (PK)', 'PK'), ('− Prerequisite planning (PR)', 'PR'), ('− Assistance fading (AF)', 'AF'), ('− Model updating (LM)', 'LM')]
post = [d['C']['post'][0]] + [r['ablation'][k]['post'] for _, k in names[1:]]
pe = [1.96 * d['C']['post'][1] / math.sqrt(N)] + [1.96 * r['ablation'][k]['post_sd'] / math.sqrt(N) for _, k in names[1:]]
aut = [d['C']['aut'][0]] + [r['ablation'][k]['aut'] for _, k in names[1:]]
y = list(range(len(names)))[::-1]
cols = [COL['C']] + ['#9AA5B1'] * 4
b = axs[0].barh(y, post, xerr=pe, capsize=3, color=cols); axs[0].bar_label(b, fmt='%.1f', fontsize=8, padding=3)
axs[0].set_yticks(y); axs[0].set_yticklabels([n for n, _ in names], fontsize=8); axs[0].set_title('Post-test (%)', fontsize=10); axs[0].set_xlim(0, 85)
b = axs[1].barh(y, aut, color=cols); axs[1].bar_label(b, fmt='%.1f', fontsize=8, padding=3)
axs[1].set_yticks(y); axs[1].set_yticklabels([]); axs[1].set_title('Autonomy index', fontsize=10); axs[1].set_xlim(0, 55)
save(fig, 'fig9_ablation.jpg')

# Fig 10: sensitivity
fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.6))
panels = [('lam', '(a) Over-assistance penalty λ', 'λ'), ('hetero', '(b) Learner heterogeneity', 'topic-level SD'),
          ('diag', '(c) Diagnostic noise', 'diagnostic error SD'), ('cerr', '(d) Content-error rate', 'h')]
for ax, (k, title, xl) in zip(axs.flat, panels):
    rows = r['sensitivity'][k]; xs = [row[0] for row in rows]
    for j, c in enumerate('ABC'):
        ax.plot(xs, [row[j + 1] for row in rows], marker='o', ms=4, color=COL[c], label=LAB[c])
    ax.set_title(title, fontsize=10); ax.set_xlabel(xl); ax.set_ylabel('Post-test (%)')
axs[0, 0].legend(frameon=False, fontsize=7)
save(fig, 'fig10_sensitivity.jpg')
print('figures written')
