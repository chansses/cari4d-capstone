#!/usr/bin/env python3
"""
Raw training FP vs Track1+2 FP (track_train_seq.py output), both against BEHAVE GT, per camera. Read-only.
GT in camera k is built exactly as slurm_logs/train_prep/check_fp_vs_gt.py does (packed obj_angles/obj_trans,
w2c from calibs via load_kinect_poses_back, frames matched by name); symmetry-aware rotation error uses the same
assets/behave-symmetries.pkl handling. Smoothness: acc_or_deg / jitter_or_deg from experiments/rot_smoothness_metrics.

Usage (repo root, in container): python experiments/track_train_data/verify_track.py SEQ
"""
import json
import os.path as osp
import sys

import joblib
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'rot_smoothness_metrics'))
from metrics import acc_or_deg, jitter_or_deg  # noqa: E402
from behave_data.utils import load_kinect_poses_back  # noqa: E402

seq = sys.argv[1]
T_ROOT = 'data/behave_train_fresh'
tr = joblib.load(f'{T_ROOT}/fp_track12/{seq}_all.pkl')
raw = joblib.load(f'{T_ROOT}/fp/{seq}_all.pkl')
assert np.array_equal(tr['fp_poses_raw'], raw['fp_poses']), 'fp_poses_raw differs from data/.../fp'
pk = joblib.load(f'{T_ROOT}/packed/{seq}_GT-packed.pkl')
obj = seq.split('_')[2]

frames = list(raw['frames'])
pidx = [pk['frames'].index(f) for f in frames]
gt_w = np.tile(np.eye(4), (len(pidx), 1, 1))
gt_w[:, :3, :3] = R.from_rotvec(pk['obj_angles'][pidx]).as_matrix()
gt_w[:, :3, 3] = pk['obj_trans'][pidx]
rots, trans = load_kinect_poses_back(osp.join('data/behave_date02_fresh/calibs', seq.split('_')[0], 'config'), [0, 1, 2, 3])
SYM = None
try:
    e = joblib.load('assets/behave-symmetries.pkl').get(obj)
    if e is not None and np.asarray(e).ndim == 3:
        SYM = np.asarray(e)[:, :3, :3]
except Exception as ex:
    print('symmetry file not used:', ex)


def rot_deg(A, B):
    return np.degrees(np.linalg.norm(R.from_matrix(np.einsum('nji,njk->nik', A, B)).as_rotvec(), axis=1))


def metrics(P, gt, mask):
    re = rot_deg(P[:, :3, :3], gt[:, :3, :3])
    te = np.linalg.norm(P[:, :3, 3] - gt[:, :3, 3], axis=1) * 100
    rs = re if SYM is None else np.min(np.stack([rot_deg(P[:, :3, :3], gt[:, :3, :3] @ S[None]) for S in SYM]), 0)
    m = dict(rot_med=np.median(re[mask]), rot_mean=re[mask].mean(), flip90=(re[mask] > 90).mean() * 100,
             rot_sym_med=np.median(rs[mask]), trans_med=np.median(te[mask]), trans_mean=te[mask].mean())
    return {k: float(v) for k, v in m.items()}


res = {}
print(f'{seq}: {len(frames)} frames, object {obj}, symmetries {"none" if SYM is None else len(SYM)}')
for k in range(raw['fp_poses'].shape[1]):
    w2c = np.eye(4); w2c[:3, :3] = rots[k]; w2c[:3, 3] = trans[k]
    gt = w2c[None] @ gt_w
    segs = tr['track_report'][k]['segments']
    occ = np.zeros(len(frames), bool)
    for s, e in segs:
        occ[s:e] = True
    allm = np.ones(len(frames), bool)
    res[k] = {}
    print(f'\n== k{k}: occluded {occ.sum()}/{len(frames)} frames in {len(segs)} segment(s), '
          f'hand-attached {tr["track_report"][k]["n_attached"]}')
    print(f'  {"":6s} {"frames":9s} {"rot_med":>8s} {"rot_mean":>8s} {"flip>90%":>8s} {"symrot_md":>9s} '
          f'{"tr_med_cm":>9s} {"tr_mean":>8s} | {"acc_or":>7s} {"jit_or":>7s}')
    for name, P in [('raw', raw['fp_poses'][:, k]), ('track', tr['fp_poses'][:, k])]:
        res[k][name] = {}
        for mname, mask in [('all', allm), ('occ', occ), ('nonocc', ~occ)]:
            if mask.sum() == 0:
                continue
            m = metrics(P, gt, mask)
            if mname == 'all':
                m['acc_or'] = float(acc_or_deg(P[:, :3, :3].astype(np.float64), gt[:, :3, :3]).mean())
                m['jitter_or'] = float(jitter_or_deg(P[:, :3, :3].astype(np.float64)).mean())
            res[k][name][mname] = m
            sm = f'{m["acc_or"]:7.2f} {m["jitter_or"]:7.2f}' if mname == 'all' else ''
            print(f'  {name:6s} {mname:9s} {m["rot_med"]:8.2f} {m["rot_mean"]:8.2f} {m["flip90"]:8.1f} '
                  f'{m["rot_sym_med"]:9.2f} {m["trans_med"]:9.2f} {m["trans_mean"]:8.2f} | {sm}')

out = f'experiments/track_train_data/verify/{seq}_verify.json'
import os; os.makedirs(osp.dirname(out), exist_ok=True)
json.dump(res, open(out, 'w'), indent=1)
print('\nsaved', out)
