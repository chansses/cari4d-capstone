"""Run prep/render_dmap_human.py (dists_h2o) on the official BEHAVE packed GT without editing repo code.

Problem: render_dmap_human.py:110-112 reads packed_data['extrinsics'] / ['intrinsics'], but the official
behave-packed-train-seqs-p{1,2}.zip (docs/train.md:144) has neither key -> KeyError.
For BEHAVE the authors take cameras from calibs instead (fp_filter_2dir.py:632-636, load_kinect_poses_back),
so do the same here, in memory only:
  - joblib.load of a *_GT-packed.pkl without 'extrinsics' -> add extrinsics (K,4,4) world->camera from
    {calib_root}/{Date}/config, and intrinsics=None (only used by the rendering branch, which BEHAVE skips:
    compute_dists=True -> 'continue' at render_dmap_human.py:139).
  - joblib.dump of that same dict -> drop the two injected keys, so the file only gains 'dists_h2o'.
dists_h2o is a nearest distance after one rigid transform, so it does not depend on which w2c is used;
the real calib is used anyway to stay with the authors' BEHAVE path.

Usage: same CLI as prep/render_dmap_human.py (run from repo root); calib root via env BEHAVE_CALIB_ROOT
(default data/behave_date02_fresh/calibs).
"""
import os, os.path as osp, runpy
import joblib
import numpy as np
from behave_data.utils import load_kinect_poses_back

CALIB_ROOT = os.environ.get('BEHAVE_CALIB_ROOT', 'data/behave_date02_fresh/calibs')
INJECTED = ('extrinsics', 'intrinsics')
_load, _dump = joblib.load, joblib.dump
_injected_ids = set()


def load(filename, *args, **kwargs):
    d = _load(filename, *args, **kwargs)
    if isinstance(d, dict) and str(filename).endswith('_GT-packed.pkl') and 'extrinsics' not in d:
        date = osp.basename(str(filename)).split('_')[0]
        config = osp.join(CALIB_ROOT, date, 'config')
        rots, trans = load_kinect_poses_back(config, [0, 1, 2, 3])
        w2c = np.tile(np.eye(4), (4, 1, 1))
        w2c[:, :3, :3] = np.stack(rots)
        w2c[:, :3, 3] = np.stack(trans)
        d['extrinsics'], d['intrinsics'] = w2c, None
        _injected_ids.add(id(d))
        print(f'[wrapper] injected extrinsics from {config} (in memory only)')
    return d


def dump(value, filename, *args, **kwargs):
    if id(value) in _injected_ids:
        value = {k: v for k, v in value.items() if k not in INJECTED}
        print(f'[wrapper] dropped injected keys before saving {filename}')
    return _dump(value, filename, *args, **kwargs)


joblib.load, joblib.dump = load, dump
runpy.run_path('prep/render_dmap_human.py', run_name='__main__')
