"""Follow-up to make_slide_figs.py: (1) report UniDepth->GT alignment scale/shift, (2) redo the depth figure with a
difference panel and medians inside the human mask, (3) crop the title off train_loss.png. Usage: python ... <out_dir>"""
import sys, numpy as np, joblib, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from behave_data.video_reader import ColorDepthController
from behave_data.behave_video import load_masks

OUT = sys.argv[1]; T = 'data/behave_train_fresh'
seq, k, tq = 'Date07_Sub04_boxlong', 1, 25.0
BG, INK, INK2 = '#F4F2EC', '#14213D', '#52514e'
plt.rcParams.update({'font.size': 15, 'figure.facecolor': BG, 'savefig.facecolor': BG, 'axes.titlecolor': INK, 'axes.titleweight': 'bold'})

al = joblib.load(f'{T}/unidepth-aligned/{seq}.{k}.depth-reg_aligned.pkl')
s, t = np.array(al['scales'], float), np.array(al['shifts'], float)
print(f'alignment k{k}: n={len(s)} scale mean {s.mean():.3f} [{s.min():.3f}, {s.max():.3f}]  shift mean {t.mean():.3f} [{t.min():.3f}, {t.max():.3f}]')

gt = ColorDepthController(f'{T}/videos/{seq}', k); color, d_gt = gt.get_closest_frame(tq)
ft = gt.get_closest_time(tq)
_, d_raw = ColorDepthController(f'{T}/unidepth/{seq}', k).get_closest_frame(tq)
_, d_al = ColorDepthController(f'{T}/unidepth-aligned/{seq}', k).get_closest_frame(tq)
d_gt, d_raw, d_al = [np.asarray(d, np.float32) / 1000. for d in (d_gt, d_raw, d_al)]
mf = h5py.File(f'{T}/masks_h5/{seq}_masks_k{k}.h5', 'r')
mh, mo = load_masks(seq, 't{:08.3f}'.format(ft), k, mf)
hum = None if mh is None else (np.asarray(mh) > 127)
if hum is not None and hum.shape != d_gt.shape:
    hum = np.array(Image.fromarray(hum.astype(np.uint8) * 255).resize(d_gt.shape[::-1], Image.NEAREST)) > 0
def med(d, m=None):
    v = d[(d > 0) & (m if m is not None else True)]
    return np.median(v) if v.size else float('nan')
print(f'frame t={ft:.3f}: median whole GT {med(d_gt):.3f} raw {med(d_raw):.3f} aligned {med(d_al):.3f}')
if hum is not None:
    print(f'  inside human mask: GT {med(d_gt, hum):.3f} raw {med(d_raw, hum):.3f} aligned {med(d_al, hum):.3f}  (pixels {int(hum.sum())})')
diff = np.where((d_al > 0) & (d_raw > 0), d_al - d_raw, np.nan)
print(f'  aligned-raw: median {np.nanmedian(diff):.3f} m, p5 {np.nanpercentile(diff, 5):.3f}, p95 {np.nanpercentile(diff, 95):.3f}')

v = d_gt[d_gt > 0]; lo, hi = np.percentile(v, 2), np.percentile(v, 98)
cmap = matplotlib.colormaps['Blues_r'].copy(); cmap.set_bad('#000000')
fig, axes = plt.subplots(1, 5, figsize=(17, 4.0), gridspec_kw={'wspace': 0.08})
panels = [(color, 'color'), (d_gt, 'Kinect depth (GT)'), (d_raw, 'UniDepth (raw)'), (d_al, 'UniDepth aligned to GT')]
for ax, (img, ti) in zip(axes, panels):
    if img.ndim == 3:
        ax.imshow(img)
    else:
        im = ax.imshow(np.ma.masked_where(img <= 0, img), cmap=cmap, vmin=lo, vmax=hi)
        if hum is not None: ti += f'\nperson median {med(img, hum):.2f} m'
    ax.set_title(ti, fontsize=14); ax.axis('off')
lim = np.nanpercentile(np.abs(diff), 98)
imd = axes[4].imshow(diff, cmap='RdBu_r', vmin=-lim, vmax=lim)
axes[4].set_title(f'aligned - raw (m)\nmedian {np.nanmedian(diff):+.2f} m', fontsize=14); axes[4].axis('off')
cb = fig.colorbar(im, ax=axes[:4], fraction=0.012, pad=0.01); cb.set_label('depth (m)')
cb2 = fig.colorbar(imd, ax=axes[4], fraction=0.046, pad=0.02)
fig.savefig(f'{OUT}/depth_compare.png', dpi=100, bbox_inches='tight'); plt.close(fig)
print('depth_compare.png redone')

im = Image.open(f'{OUT}/train_loss.png'); w, h = im.size
im.crop((0, 52, w, h)).save(f'{OUT}/train_loss_notitle.png'); print('train_loss_notitle.png', im.size)
