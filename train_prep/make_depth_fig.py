"""Depth figure v3: what align_monodmap.py actually does. It fits scale/shift on the human+object mask and applies them
ONLY inside that mask (prep/align_monodmap.py:126-135); the background stays raw UniDepth. So the figure crops to the
mask region and scales the difference panel from in-mask values. Mask time = nearest 30 fps grid time, as the pipeline does.
Usage: python make_depth_fig.py <out_png>"""
import sys, json, numpy as np, joblib, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from behave_data.video_reader import ColorDepthController
from behave_data.behave_video import load_masks

out = sys.argv[1]; T = 'data/behave_train_fresh'
seq, k, tq = 'Date07_Sub04_boxlong', 1, 25.0
BG, INK = '#F4F2EC', '#14213D'
plt.rcParams.update({'font.size': 15, 'figure.facecolor': BG, 'savefig.facecolor': BG, 'axes.titlecolor': INK, 'axes.titleweight': 'bold'})

gt = ColorDepthController(f'{T}/videos/{seq}', k); color, d_gt = gt.get_closest_frame(tq); ft = gt.get_closest_time(tq)
_, d_raw = ColorDepthController(f'{T}/unidepth/{seq}', k).get_closest_frame(tq)
_, d_al = ColorDepthController(f'{T}/unidepth-aligned/{seq}', k).get_closest_frame(tq)
d_gt, d_raw, d_al = [np.asarray(d, np.float32) / 1000. for d in (d_gt, d_raw, d_al)]
# frame index -> scale/shift (align loop iterates video frames in order)
times = np.array(json.load(open(f'{T}/videos/{seq}.{k}.time.json')), float) if False else None
al = joblib.load(f'{T}/unidepth-aligned/{seq}.{k}.depth-reg_aligned.pkl')
grid = 't{:08.3f}'.format(round(round((ft - 3.0) * 30) / 30 + 3.0, 3))
mh, mo = load_masks(seq, grid, k, h5py.File(f'{T}/masks_h5/{seq}_masks_k{k}.h5', 'r'))
m = (np.asarray(mh) > 127) | (np.asarray(mo) > 127)
diff = d_al - d_raw
inm = m & (d_al > 0) & (d_raw > 0)
nz = np.abs(diff) > 1e-4
print(f'frame {ft:.3f} mask {grid}: mask px {int(m.sum())}, changed px {int(nz.sum())}, changed px inside mask {int((nz & m).sum())}')
print(f'  inside mask median: GT {np.median(d_gt[m & (d_gt > 0)]):.3f}  raw {np.median(d_raw[inm]):.3f}  aligned {np.median(d_al[inm]):.3f}  diff {np.median(diff[inm]):+.3f}')
# per-frame scale/shift: estimate from the in-mask relation aligned = s*raw + t (exact up to uint16 rounding)
A = np.stack([d_raw[inm], np.ones(inm.sum())], 1); s, t = np.linalg.lstsq(A, d_al[inm], rcond=None)[0]
print(f'  fitted on this frame: scale {s:.3f}, shift {t:+.3f} m   (sequence scale mean {np.mean(al["scales"]):.3f})')
ys, xs = np.nonzero(m); pad = 40
y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, m.shape[0]); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, m.shape[1])
crop = lambda a: a[y0:y1, x0:x1]
v = d_gt[m & (d_gt > 0)]; lo, hi = np.percentile(v, 1) - 0.3, np.percentile(v, 99) + 0.3
cmap = matplotlib.colormaps['Blues_r'].copy(); cmap.set_bad('#000000')
fig, axes = plt.subplots(1, 5, figsize=(17, 5.2), gridspec_kw={'wspace': 0.06})
axes[0].imshow(crop(color)); axes[0].set_title('color (crop)', fontsize=15)
for ax, img, ti in zip(axes[1:4], [d_gt, d_raw, d_al], ['Kinect depth (GT)', 'UniDepth (raw)', 'UniDepth aligned']):
    im = ax.imshow(np.ma.masked_where(crop(img) <= 0, crop(img)), cmap=cmap, vmin=lo, vmax=hi)
    vv = img[m & (img > 0)]; ax.set_title(f'{ti}\nperson+object median {np.median(vv):.2f} m', fontsize=14)
dm = np.where(crop(m), crop(diff), np.nan); lim = max(np.nanpercentile(np.abs(dm), 98), 0.05)
imd = axes[4].imshow(dm, cmap='RdBu_r', vmin=-lim, vmax=lim)
axes[4].set_title(f'aligned - raw (inside mask)\nscale {s:.2f}, shift {t:+.2f} m', fontsize=14)
for ax in axes: ax.axis('off')
cb = fig.colorbar(im, ax=axes[1:4], orientation='horizontal', fraction=0.05, pad=0.04); cb.set_label('depth (m)')
cb2 = fig.colorbar(imd, ax=axes[4], orientation='horizontal', fraction=0.05, pad=0.04); cb2.set_label('difference (m)')
fig.savefig(out, dpi=100, bbox_inches='tight'); print('saved', out)
