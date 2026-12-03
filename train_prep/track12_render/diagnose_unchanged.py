"""Diagnose compare_render.py 'unchg_diff' entries (read-only): pose unchanged by Track1+2 but perturb_0 differs.

For each such entry prints rgba dtype/range, pose diff, #differing pixels (vs image / object area) and the
share of differing pixels lying on the object silhouette boundary (alpha edge, +-2 px) -> raster noise if small & on edge.

Usage: python diagnose_unchanged.py <SEQ> <new_render_dir> <base_render_dir> <fp_track12_dir> [stride=5]
"""
import sys, pickle
import h5py, joblib, numpy as np


def load(f, key):
    return pickle.loads(f[key][()].tobytes())


def boundary(m, r=2):
    dil, ero = m.copy(), m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            s = np.roll(np.roll(m, dy, 0), dx, 1)
            dil |= s; ero &= s
    return dil & ~ero


seq, new_dir, base_dir, fp_dir = sys.argv[1:5]
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 5
fp = joblib.load(f'{fp_dir}/{seq}_all.pkl')
P, R, frames = np.asarray(fp['fp_poses']), np.asarray(fp['fp_poses_raw']), fp['frames']
changed = np.abs(P - R).reshape(len(frames), P.shape[1], -1).max(-1) > 1e-6
fn = h5py.File(f'{new_dir}/{seq}_render.h5', 'r')
fb = h5py.File(f'{base_dir}/{seq}_render.h5', 'r')
rows = []
for i in range(0, len(frames), stride):
    for k in range(P.shape[1]):
        if changed[i, k]:
            continue
        a = f'{seq}+{frames[i]}_k{k}_perturb_0'
        An, Ab = load(fn, a), load(fb, a)
        pose_d = np.abs(np.asarray(An['pose'], np.float64) - np.asarray(Ab['pose'], np.float64)).max()
        rn, rb = np.asarray(An['rgba']), np.asarray(Ab['rgba'])
        if np.array_equal(rn, rb) and pose_d <= 1e-8:
            continue
        if not rows:
            print(f'rgba dtype {rn.dtype} shape {rn.shape} range [{rb.min()}, {rb.max()}]; keys {sorted(An.keys())}')
        d = np.abs(rn.astype(np.float32) - rb.astype(np.float32))
        pix = d.reshape(-1, d.shape[-1]).max(-1).reshape(d.shape[:2]) > 0 if d.ndim == 3 else d > 0
        def sil(A, r):  # object silhouette: mask_o if it matches the image size, else non-black rgb
            m = np.asarray(A['mask_o']).squeeze()
            return m > 0 if m.shape == pix.shape else (r.reshape(*pix.shape, -1) > 0).any(-1)
        alpha = sil(Ab, rb)
        obj = max(int(alpha.sum()), 1)
        edge = boundary(alpha) | boundary(sil(An, rn))
        md = np.abs(np.asarray(An['mask_o'], np.float32) - np.asarray(Ab['mask_o'], np.float32)).max()
        print(f'    mask_o shape {np.asarray(Ab["mask_o"]).shape} max diff {md}', end='')
        npx = int(pix.sum())
        on_edge = int((pix & edge).sum())
        rows.append((npx, on_edge))
        print(f'{frames[i]} k{k}: pose_d {pose_d:.2e}  diff_px {npx} ({npx / pix.size * 100:.4f}% img, '
              f'{npx / obj * 100:.3f}% obj {obj}px)  on_edge {on_edge}/{npx}  max {d.max():.3f} mean(diff px) '
              f'{d.max(-1)[pix].mean() if npx else 0:.3f}')
tot = sum(r[0] for r in rows); te = sum(r[1] for r in rows)
print(f'SUMMARY entries {len(rows)}  diff_px total {tot}  on_edge {te} ({te / max(tot, 1) * 100:.1f}%)  '
      f'max diff_px/entry {max([r[0] for r in rows] or [0])}')
