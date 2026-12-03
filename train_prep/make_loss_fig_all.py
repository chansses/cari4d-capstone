"""All active training-check losses (train_1seq_110088), 3 panels: object / human / contact+total, white bg.
Usage: python make_loss_fig_all.py <out_dir>"""
import sys, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
LOGS = '/ceph_data/chanse0727/slurm_logs/train_prep/logs'
BG, INK, INK2, GRID = '#FFFFFF', '#14213D', '#52514e', '#d9d5cb'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
plt.rcParams.update({'font.size': 15, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG,
                     'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False})
panels = [('Object', [('rotation delta (r)', 'r'), ('rotation abs (r_abs)', 'r_abs'), ('translation (t)', 't')]),
          ('Human', [('joint rot (hum_r)', 'hum_r'), ('position (hum_t)', 'hum_t'), ('joints 3D (hum_j)', 'hum_j'), ('shape (hum_b)', 'hum_b')]),
          ('Contact / total', [('contact', 'contact'), ('total', 'tot')])]
data = {}; steps = []
for line in open(f'{LOGS}/train_1seq_110088.out'):
    m = re.search(r' step (\d+) hum_r', line)
    if not m: continue
    vals = dict(re.findall(r'(\w+):\s*([\d.]+)', line.split(' step ', 1)[1]))
    if float(vals['tot']) == 0: continue
    steps.append(int(m.group(1)))
    for k, v in vals.items(): data.setdefault(k, []).append(float(v))
steps = np.array(steps); W = 15; x = steps[W - 1:]
fig, axes = plt.subplots(1, 3, figsize=(18, 6.6))
for ax, (title, items) in zip(axes, panels):
    top = 1.4
    for i, (name, key) in enumerate(items):
        y = np.convolve(np.array(data[key]), np.ones(W) / W, mode='valid'); y = y / y[0]
        ax.plot(x, y, color=CAT[i], lw=2.2, label=f'{name}  {y[-1]:.2f}x'); top = max(top, y.max() * 1.08)
    ax.axhline(1, color=INK2, lw=1, ls='--')
    ax.set_ylim(0, top); ax.set_xlim(0, steps[-1] + 5)
    ax.set_title(title, loc='left', fontsize=17); ax.set_xlabel('training step')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=13.5, labelcolor=INK)
axes[0].set_ylabel(f'loss / start ({W}-step mean)')
fig.tight_layout(); fig.savefig(f'{OUT}/train_loss_all.png', dpi=100); plt.close(fig)
for t, items in panels:
    for name, key in items:
        y = np.convolve(np.array(data[key]), np.ones(W) / W, mode='valid'); print(key, round(y[-1] / y[0], 2), 'max', round((y / y[0]).max(), 2))
