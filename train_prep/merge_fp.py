"""Merge per-camera FP outputs {seq}_{start:06d}-{end:06d}_k{k}.pkl ->{seq}_all.pkl (read by prep/render_fp_nlf.py).

Same rule as prep/fp_behave.py:merge_pickles (concat every key on axis=1, keep one 'frames',
drop 'backward'/'vis_thres'), but with its indentation bug fixed: merge_pickles concatenates
inside the per-file loop, so the 2nd camera's .append() hits an ndarray and crashes. It only
worked for inference because fp_hy3d_2dir.py runs a single selected camera.
Extra checks: all requested cameras present, identical 'frames' across cameras.

Usage: python merge_fp.py <fp_dir> <seq> [--cams 0 1 2 3]
"""
import argparse, os.path as osp, sys
from glob import glob
import joblib, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('fp_dir'); ap.add_argument('seq')
ap.add_argument('--cams', nargs='+', type=int, default=[0, 1, 2, 3])
a = ap.parse_args()

# fp_filter_2dir.py saves {seq}_{start:06d}-{end:06d}_k{k}.pkl (behave_video.py:135 + fp_filter_2dir.py:47);
# find them by glob like merge_pickles does (fp_behave.py:305), one file per camera required
files = []
for k in a.cams:
    found = [f for f in sorted(glob(osp.join(a.fp_dir, f'{a.seq}_*_k{k}.pkl'))) if '_all' not in osp.basename(f)]
    if len(found) != 1:
        sys.exit(f'k{k}: expected exactly 1 camera output, found {found}')
    files.append(found[0])

dnew, frames = {}, None
for k, f in zip(a.cams, files):
    d = joblib.load(f)
    print(f'k{k}:', {kk: getattr(v, 'shape', len(v) if hasattr(v, '__len__') else v) for kk, v in d.items()})
    for kk, v in d.items():
        if kk == 'frames':
            if frames is None:
                frames = v  # keep original object/type, as merge_pickles does
            elif list(v) != list(frames):
                sys.exit(f'frames differ for k{k}: {len(v)} vs {len(frames)}')
        elif kk in ('backward', 'vis_thres'):
            continue
        else:
            dnew.setdefault(kk, []).append(v)

for kk, v in dnew.items():
    dnew[kk] = np.concatenate(v, axis=1)
    print('merged', kk, dnew[kk].shape)
dnew['frames'] = frames
out = osp.join(a.fp_dir, f'{a.seq}_all.pkl')
joblib.dump(dnew, out)
print('saved', out, 'frames:', len(frames))
