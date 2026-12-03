"""Make 4 PNG figures for the progress slides (read-only on data). Run from repo root inside the container.
1 fp_rot_timeline.png   FP rotation error vs GT over time, 3 sequences x 4 cameras
2 template_offsets.png  distance of each BEHAVE template's center from the origin (from the centering job log)
3 depth_compare.png     one frame: color | Kinect GT depth | UniDepth raw | UniDepth aligned to GT (same color scale)
4 train_loss.png        1-sequence training check: losses indexed to their start (rolling mean)
Usage: python make_slide_figs.py <out_dir>
"""
import sys, os, re, os.path as osp
import numpy as np, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from behave_data.utils import load_kinect_poses_back
from behave_data.video_reader import ColorDepthController

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
T = 'data/behave_train_fresh'; CAL = 'data/behave_date02_fresh/calibs'
LOGS = '/ceph_data/chanse0727/slurm_logs/train_prep/logs'
BG, INK, INK2, GRID = '#F4F2EC', '#14213D', '#52514e', '#d9d5cb'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']   # reference palette slots 1-5, fixed order
plt.rcParams.update({'font.size': 15, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titleweight': 'bold', 'figure.facecolor': BG,
                     'axes.facecolor': BG, 'savefig.facecolor': BG, 'axes.spines.top': False, 'axes.spines.right': False})


def rot_err(seq, fp_dir=f'{T}/fp', packed_dir=f'{T}/packed'):
    fp = joblib.load(f'{fp_dir}/{seq}_all.pkl'); pk = joblib.load(f'{packed_dir}/{seq}_GT-packed.pkl')
    frames = list(fp['frames']); idx = [pk['frames'].index(f) for f in frames]
    Rw = R.from_rotvec(pk['obj_angles'][idx]).as_matrix()
    rots, _ = load_kinect_poses_back(osp.join(CAL, seq.split('_')[0], 'config'), [0, 1, 2, 3])
    t = np.array([float(f[1:]) for f in frames])
    errs = []
    for k in range(4):
        Rg = rots[k][None] @ Rw; Rp = fp['fp_poses'][:, k, :3, :3]
        errs.append(np.degrees(np.linalg.norm(R.from_matrix(np.einsum('nji,njk->nik', Rp, Rg)).as_rotvec(), axis=1)))
    return t, np.stack(errs)


# 1. FP rotation error timeline
seqs = [('Date07_Sub04_chairblack_lift', 'chairblack (same object as authors\' example)'),
        ('Date01_Sub01_backpack_back', 'backpack (soft, front/back look alike)'),
        ('Date02_Sub02_boxlarge_hand', 'box (180-degree symmetric)')]
fig, axes = plt.subplots(3, 1, figsize=(16, 8.2), sharey=True)
for ax, (seq, title) in zip(axes, seqs):
    t, e = rot_err(seq)
    for k in range(4):
        ax.plot(t, e[k], color=CAT[k], lw=1.4, label=f'camera k{k}')
    ax.axhline(90, color=INK2, lw=1, ls='--')
    ax.set_ylim(0, 185); ax.set_yticks([0, 90, 180]); ax.set_xlim(t[0], t[-1])
    ax.grid(axis='y', color=GRID, lw=0.8)
    med = np.median(e, axis=1)
    ax.set_title(f'{title}   |   median per camera: ' + ' / '.join(f'{m:.0f}' for m in med) + ' deg', loc='left', fontsize=16)
    ax.set_ylabel('rot. error (deg)')
axes[-1].set_xlabel('time (s)')
axes[0].legend(ncol=4, loc='upper right', frameon=False, bbox_to_anchor=(1, 1.42))
fig.tight_layout(); fig.savefig(f'{OUT}/fp_rot_timeline.png', dpi=100); plt.close(fig)
print('1 saved')

# 2. template center offsets (from center_behave_templates.py log)
rows = []
for line in open(f'{LOGS}/center_tmpl_109971.out'):
    m = re.match(r'^(\w+)\s+center .*\(\|c\|=([\d.]+) m\)', line)
    if m: rows.append((m.group(1), float(m.group(2))))
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(16, 8.2))
names = [r[0] for r in rows]; vals = np.array([r[1] for r in rows])
colors = [CAT[1] if v > 0.5 else '#b9b5ab' for v in vals]
ax.barh(names, vals, color=colors, height=0.72)
for i, v in enumerate(vals):
    ax.text(v + 0.02, i, f'{v:.2f} m' if v >= 0.1 else f'{v * 100:.1f} cm', va='center', fontsize=13, color=INK)
ax.set_xlim(0, 1.65); ax.set_xlabel('distance of template center from origin (m)')
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title(f'{int((vals > 0.5).sum())} of {len(vals)} BEHAVE templates are 0.9-1.4 m off the origin (code assumes centered)', loc='left', fontsize=17)
fig.tight_layout(); fig.savefig(f'{OUT}/template_offsets.png', dpi=100); plt.close(fig)
print('2 saved')

# 3. depth comparison (pipeline's own reader)
seq, k, tq = 'Date07_Sub04_boxlong', 1, 25.0
gt = ColorDepthController(f'{T}/videos/{seq}', k); color, d_gt = gt.get_closest_frame(tq)
_, d_raw = ColorDepthController(f'{T}/unidepth/{seq}', k).get_closest_frame(tq)
_, d_al = ColorDepthController(f'{T}/unidepth-aligned/{seq}', k).get_closest_frame(tq)
ds = [np.asarray(d, np.float32) / 1000. for d in (d_gt, d_raw, d_al)]
v = ds[0][ds[0] > 0]; lo, hi = np.percentile(v, 2), np.percentile(v, 98)
fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
titles = ['color', 'Kinect depth (GT)', 'UniDepth (raw)', 'UniDepth aligned to GT']
cmap = matplotlib.colormaps['Blues_r'].copy(); cmap.set_bad('#000000')
for ax, img, ti in zip(axes, [color] + ds, titles):
    if img.ndim == 3:
        ax.imshow(img)
    else:
        im = ax.imshow(np.ma.masked_where(img <= 0, img), cmap=cmap, vmin=lo, vmax=hi)
        vv = img[img > 0]; ti += f'\nmedian {np.median(vv):.2f} m'
    ax.set_title(ti, fontsize=15); ax.axis('off')
cb = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01); cb.set_label('depth (m)')
fig.savefig(f'{OUT}/depth_compare.png', dpi=100, bbox_inches='tight'); plt.close(fig)
print('3 saved', [f'{np.median(d[d > 0]):.2f}' for d in ds])

# 4. training-check loss curves
keys = {'total': 'tot', 'object translation': 't', 'human joints': 'hum_j', 'contact': 'contact', 'object rotation': 'r'}
data = {k: [] for k in keys}; steps = []
for line in open(f'{LOGS}/train_1seq_110088.out'):
    m = re.search(r' step (\d+) hum_r', line)
    if not m: continue
    vals = dict(re.findall(r'(\w+):\s*([\d.]+)', line.split(' step ', 1)[1]))
    if float(vals['tot']) == 0: continue          # k3 clips are fully excluded (loss 0)
    steps.append(int(m.group(1)))
    for k, key in keys.items(): data[k].append(float(vals[key]))
steps = np.array(steps); W = 15
fig, ax = plt.subplots(figsize=(16, 7))
for i, (k, ys) in enumerate(data.items()):
    y = np.convolve(np.array(ys), np.ones(W) / W, mode='valid'); y = y / y[0]
    x = steps[W - 1:]
    ax.plot(x, y, color=CAT[i], lw=2.2)
    ax.text(x[-1] + 4, y[-1], f'{k} ({y[-1]:.2f}x)', va='center', fontsize=14, color=INK)
ax.axhline(1, color=INK2, lw=1, ls='--')
ax.set_xlim(0, steps[-1] + 75); ax.set_ylim(0, max(1.4, ax.get_ylim()[1]))
ax.set_xlabel('training step (one sequence, 15 min)'); ax.set_ylabel(f'loss / start ({W}-step mean)')
ax.grid(axis='y', color=GRID, lw=0.8)
ax.set_title('Translation, joint and contact losses fall; rotation stays flat', loc='left', fontsize=17)
fig.tight_layout(); fig.savefig(f'{OUT}/train_loss.png', dpi=100); plt.close(fig)
print('4 saved')
