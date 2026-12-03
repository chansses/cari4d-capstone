"""List render h5 '_input' entries that differ between Track1+2 and baseline (read-only). Inputs do not use the FP pose,
so they should be identical. Prints frame, kinect and which of RGB / mask_h / mask_o / xyz differ, and by how much.

Usage: python diagnose_input.py <SEQ> <new_render_dir> <base_render_dir> <fp_track12_dir> [stride=1]
"""
import sys, pickle
import h5py, joblib, numpy as np


def load(f, key):
    return pickle.loads(f[key][()].tobytes())


seq, new_dir, base_dir, fp_dir = sys.argv[1:5]
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
fp = joblib.load(f'{fp_dir}/{seq}_all.pkl')
frames, K = fp['frames'], np.asarray(fp['fp_poses']).shape[1]
fn = h5py.File(f'{new_dir}/{seq}_render.h5', 'r')
fb = h5py.File(f'{base_dir}/{seq}_render.h5', 'r')
n, nd = 0, 0
for i in range(0, len(frames), stride):
    for k in range(K):
        key = f'{seq}+{frames[i]}_k{k}_input'
        if key not in fn or key not in fb:
            print('MISSING', key); continue
        A, B = load(fn, key), load(fb, key)
        ra, rb = np.asarray(A['rgbmB']).astype(np.float32), np.asarray(B['rgbmB']).astype(np.float32)
        xa, xb = np.asarray(A['xyzB'], np.float32), np.asarray(B['xyzB'], np.float32)
        n += 1
        if np.array_equal(ra, rb) and np.array_equal(xa, xb):
            continue
        nd += 1
        d = np.abs(ra - rb)
        names = ['R', 'G', 'B', 'mask_h', 'mask_o']
        parts = [f'{names[c]} px {int((d[..., c] > 0).sum())} max {d[..., c].max():.0f}' for c in range(d.shape[-1])]
        dx = np.abs(xa - xb)
        print(f'{frames[i]} k{k}: shape {ra.shape}  ' + ', '.join(parts) + f', xyz px {int((dx.max(-1) > 0).sum())} max {np.nanmax(dx):.4f}')
print(f'SUMMARY {seq}: {nd}/{n} input entries differ (stride {stride})')
