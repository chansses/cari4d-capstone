"""Dump training inputs from a render h5 as a PNG grid (read-only).

Each h5 entry is a pickled dict stored as np.void (prep/render_fp_nlf.py:189-211):
  {seq}+{frame}_k{k}_perturb_0 : A = render at the FP pose  -> rgba (224,224,4), depth, mask_o (224,224,2: visible, full), pose, K_roi, bbox
  {seq}+{frame}_k{k}_input     : B = real observation crop -> rgbmB (224,224,5: rgb + human mask + object mask), xyzB (224,224,3)
  {seq}_w2c                    : cameras, mesh diameter, normalizers
One row per (frame, camera): A rgb | A object mask (visible=white, occluded part=grey) | A depth | B rgb | B masks (red=human, green=object) | B depth (z of xyzB)

Usage: python inspect_render_h5.py <render.h5> <out.png> [n_frames=3] [cams=0,1,2,3]
"""
import sys, pickle
import h5py, numpy as np, imageio


def load(f, key):
    return pickle.loads(f[key][()].tobytes())


def depth_vis(z):
    z = np.asarray(z, dtype=np.float32)
    v = z > 0
    out = np.zeros(z.shape + (3,), np.uint8)
    if v.any():
        lo, hi = np.percentile(z[v], 2), np.percentile(z[v], 98)
        g = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
        out[..., 0] = (255 * (1 - g)) * v
        out[..., 2] = (255 * g) * v
        out[..., 1] = 80 * v
    return out


h5_path, out_path = sys.argv[1], sys.argv[2]
n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 3
cams = [int(c) for c in (sys.argv[4] if len(sys.argv) > 4 else '0,1,2,3').split(',')]
f = h5py.File(h5_path, 'r')
keys = list(f.keys())
seq = [k for k in keys if k.endswith('_w2c')][0][:-4]
frames = sorted({k.split('+')[1].split('_k')[0] for k in keys if k.endswith('_input')})
pick = [frames[i] for i in np.linspace(0, len(frames) - 1, n_frames).astype(int)]
meta = load(f, f'{seq}_w2c')
print(f'{seq}: {len(keys)} keys, {len(frames)} frames, mesh_diameter {meta["mesh_diameter"]:.3f}, picked {pick}')
rows = []
for fr in pick:
    for k in cams:
        a_key, b_key = f'{seq}+{fr}_k{k}_perturb_0', f'{seq}+{fr}_k{k}_input'
        if a_key not in f or b_key not in f:
            print('missing', a_key); continue
        A, B = load(f, a_key), load(f, b_key)
        a_rgb = A['rgba'][..., :3].astype(np.uint8)
        m = A['mask_o']; a_mask = np.zeros(m.shape[:2] + (3,), np.uint8)
        a_mask[m[..., 1] > 0] = 110; a_mask[m[..., 0] > 0] = 255
        b = B['rgbmB']; b_rgb = b[..., :3].astype(np.uint8)
        b_mask = (b_rgb * 0.4).astype(np.uint8)
        b_mask[b[..., 3] > 0, 0] = 255; b_mask[b[..., 4] > 0, 1] = 255
        row = np.concatenate([a_rgb, a_mask, depth_vis(A['depth']), b_rgb, b_mask, depth_vis(B['xyzB'][..., 2])], 1)
        rows.append(row)
        print(f'{fr} k{k}: A pose t={np.round(A["pose"][:3, 3], 3)}  A obj px vis/full={int((m[...,0]>0).sum())}/{int((m[...,1]>0).sum())}  B human/obj px={int((b[...,3]>0).sum())}/{int((b[...,4]>0).sum())}')
imageio.imwrite(out_path, np.concatenate(rows, 0))
print('saved', out_path)
