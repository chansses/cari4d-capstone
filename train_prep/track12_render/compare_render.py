"""Compare a Track1+2 render h5 against the baseline render h5 of the same sequence (read-only).

Expected (prep/render_fp_nlf.py renders A = object at fp_poses[i, k]; B = real crop, FP-independent):
  frames where fp_track12 'fp_poses' != 'fp_poses_raw' : perturb_0 pose/rgba differ from baseline
  frames where they are equal                           : perturb_0 identical to baseline
  every frame                                           : input (rgbmB, xyzB) identical to baseline
Entries are pickled dicts stored as np.void (same loader as ../inspect_render_h5.py).

Usage: python compare_render.py <SEQ> <new_render_dir> <base_render_dir> <fp_track12_dir> [stride=5]
"""
import sys, pickle
import h5py, joblib, numpy as np


def load(f, key):
    return pickle.loads(f[key][()].tobytes())


seq, new_dir, base_dir, fp_dir = sys.argv[1:5]
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 5
fp = joblib.load(f'{fp_dir}/{seq}_all.pkl')
P, R, frames = np.asarray(fp['fp_poses']), np.asarray(fp['fp_poses_raw']), fp['frames']
changed = np.abs(P - R).reshape(len(frames), P.shape[1], -1).max(-1) > 1e-6  # (T, K)
print(f'{seq}: {len(frames)} frames, cams {P.shape[1]}, changed (frame,cam) {changed.sum()}/{changed.size}')
fn = h5py.File(f'{new_dir}/{seq}_render.h5', 'r')
fb = h5py.File(f'{base_dir}/{seq}_render.h5', 'r')
cnt = dict(chg_diff=0, chg_same=0, unchg_same=0, unchg_diff=0, inp_same=0, inp_diff=0, missing=0)
pose_err, unchg_rgba_diff = [], []
for i in range(0, len(frames), stride):
    fr = frames[i]
    for k in range(P.shape[1]):
        a, b = f'{seq}+{fr}_k{k}_perturb_0', f'{seq}+{fr}_k{k}_input'
        if a not in fn or a not in fb or b not in fn or b not in fb:
            cnt['missing'] += 1; continue
        An, Ab = load(fn, a), load(fb, a)
        same_a = np.allclose(An['pose'], Ab['pose']) and np.array_equal(An['rgba'], Ab['rgba'])
        if changed[i, k]:
            cnt['chg_diff' if not same_a else 'chg_same'] += 1
            pose_err.append(np.abs(np.asarray(An['pose'])[:3, 3] - np.asarray(P[i, k])[:3, 3]).max())
        else:
            cnt['unchg_same' if same_a else 'unchg_diff'] += 1
            if not same_a:
                unchg_rgba_diff.append(np.abs(An['rgba'].astype(np.float32) - Ab['rgba'].astype(np.float32)).max())
        Bn, Bb = load(fn, b), load(fb, b)
        same_b = np.array_equal(Bn['rgbmB'], Bb['rgbmB']) and np.array_equal(Bn['xyzB'], Bb['xyzB'])
        cnt['inp_same' if same_b else 'inp_diff'] += 1
print('counts', cnt)
if pose_err:
    print(f'new perturb_0 translation vs fp_track12 pose (changed entries): max abs diff {max(pose_err):.6f} m')
if unchg_rgba_diff:
    print(f'unchanged-pose entries that differ: rgba max abs diff {max(unchg_rgba_diff):.1f} (GPU raster noise if small)')
ok = cnt['chg_same'] == 0 and cnt['unchg_diff'] == 0 and cnt['inp_diff'] == 0 and cnt['missing'] == 0
print('COMPARE', 'OK' if ok else 'MISMATCH')
