"""Re-draw the 1-sequence training-check loss figure (make_slide_figs.py #4) on a white background, no title.
Usage: python make_loss_fig_white.py <out_dir>"""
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
                     'axes.spines.top': False, 'axes.spines.right': False})
keys = {'total': 'tot', 'object translation': 't', 'human joints': 'hum_j', 'contact': 'contact', 'object rotation': 'r'}
data = {k: [] for k in keys}; steps = []
for line in open(f'{LOGS}/train_1seq_110088.out'):
    m = re.search(r' step (\d+) hum_r', line)
    if not m: continue
    vals = dict(re.findall(r'(\w+):\s*([\d.]+)', line.split(' step ', 1)[1]))
    if float(vals['tot']) == 0: continue
    steps.append(int(m.group(1)))
    for k, key in keys.items(): data[k].append(float(vals[key]))
steps = np.array(steps); W = 15
fig, ax = plt.subplots(figsize=(16, 6.5))
for i, (k, ys) in enumerate(data.items()):
    y = np.convolve(np.array(ys), np.ones(W) / W, mode='valid'); y = y / y[0]
    x = steps[W - 1:]
    ax.plot(x, y, color=CAT[i], lw=2.2)
    ax.text(x[-1] + 4, y[-1], f'{k} ({y[-1]:.2f}x)', va='center', fontsize=14, color=INK)
ax.axhline(1, color=INK2, lw=1, ls='--')
ax.set_xlim(0, steps[-1] + 75); ax.set_ylim(0, max(1.4, ax.get_ylim()[1]))
ax.set_xlabel('training step (one sequence, 15 min)'); ax.set_ylabel(f'loss / start ({W}-step mean)')
ax.grid(axis='y', color=GRID, lw=0.8)
fig.tight_layout(); fig.savefig(f'{OUT}/train_loss_white.png', dpi=100); plt.close(fig)
print('train_loss_white.png done')
