"""Per camera: rotation error of the first FP frame vs GT, and how frames with rot error >90deg are grouped
(long runs -> a wrong pick carried by tracking; short scattered -> tracking glitches). Read-only.
Usage (repo root): python check_fp_firstframe.py <seq> <fp_dir> <packed_dir> <calib_root>
"""
import sys, os.path as osp
import joblib, numpy as np
from scipy.spatial.transform import Rotation as R
from behave_data.utils import load_kinect_poses_back

seq, fp_dir, packed_dir, calib_root = sys.argv[1:5]
fp = joblib.load(osp.join(fp_dir, f'{seq}_all.pkl')); pk = joblib.load(osp.join(packed_dir, f'{seq}_GT-packed.pkl'))
frames = list(fp['frames']); pidx = [pk['frames'].index(f) for f in frames]
Rw = R.from_rotvec(pk['obj_angles'][pidx]).as_matrix()
rots, _ = load_kinect_poses_back(osp.join(calib_root, seq.split('_')[0], 'config'), [0, 1, 2, 3])
print(f'{seq}: {len(frames)} frames, first {frames[0]}')
for k in range(4):
    Rg = rots[k][None] @ Rw
    Rp = fp['fp_poses'][:, k, :3, :3]
    e = np.degrees(np.linalg.norm(R.from_matrix(np.einsum('nji,njk->nik', Rp, Rg)).as_rotvec(), axis=1))
    bad = e > 90
    runs, n = [], 0
    for b in bad:
        if b: n += 1
        elif n: runs.append(n); n = 0
    if n: runs.append(n)
    runs = sorted(runs, reverse=True)
    first10 = ' '.join(f'{x:.0f}' for x in e[:10])
    print(f'  k{k}: first-frame rot err {e[0]:6.1f} deg | first 10 frames: {first10} | >90deg frames {bad.sum()} in {len(runs)} runs, '
          f'longest runs {runs[:5]}, frames in runs>=30: {sum(r for r in runs if r >= 30)}')
