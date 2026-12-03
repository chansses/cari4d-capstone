#!/usr/bin/env python3
"""
FP-level (pre-CoCoNet/Step5/Step6) full metric comparison for Track2
(hand_attach_v4) vs the occlusion-segment baseline (occlusion-only spline
interpolation, i.e. what the pipeline would use in that segment without
Track2), restricted to the occlusion segments only (that's the only place
the two poses differ) and to frames with real mocap GT.

Reuses experiments/rot_smoothness_metrics/metrics.py (acc_ot/jitter_ot -
verbatim copy of eval_normalize.py's own translation smoothness metrics;
acc_or_deg/jitter_or_deg - the rotation analogue built this session) and
_common.py's load_seq (GT loader already used by hand_attach_v4.py itself) -
no metric math is reimplemented here.
"""
import json
import sys
import os

sys.path.append(os.getcwd())
sys.path.append('experiments/rot_smoothness_metrics')
sys.path.append('experiments/track1_track2_reproduction/track2_hand_attach')

import joblib
import numpy as np
import torch

from metrics import acc_ot, jitter_ot, acc_or_deg, jitter_or_deg
from _common import load_seq

SEQ = 'Date03_Sub03_chairblack_lift'

spline = joblib.load(f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{SEQ}_all.pkl')
ha = joblib.load(f'experiments/track1_track2_reproduction/track2_hand_attach/out/{SEQ}_all_handattach_v4.pkl')
seg_info = json.load(open(f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{SEQ}_segments.json'))
segments = seg_info['segments']

views_map = json.load(open('splits/selected-views-map.json'))
d = load_seq(SEQ, views_map)
gt_R, gt_t, has_gt = d['gt_R'], d['gt_t'], d['has_gt']

spline_R = spline['fp_poses'][:, 0, :3, :3]
spline_t = spline['fp_poses'][:, 0, :3, 3]
ha_R = ha['fp_poses'][:, 0, :3, :3]
ha_t = ha['fp_poses'][:, 0, :3, 3]


def to_pose_abs(R, t):
    T = len(R)
    pose = np.tile(np.eye(4, dtype=np.float32), (T, 1, 1))
    pose[:, :3, :3] = R
    pose[:, :3, 3] = t
    return torch.from_numpy(pose).float()


results = {}
for name, R, t in [('baseline_spline', spline_R, spline_t), ('track2_v4', ha_R, ha_t)]:
    per_seg = []
    for s, e in segments:
        if not has_gt[s:e].all():
            print(f'  [WARN] segment [{s}:{e}) has incomplete GT, skipping for acc/jitter (need contiguous)')
            continue
        seg_pr = to_pose_abs(R[s:e], t[s:e])
        seg_gt = to_pose_abs(gt_R[s:e], gt_t[s:e])
        rot_err = np.degrees(np.arccos(np.clip(
            (np.trace(np.matmul(np.transpose(R[s:e], (0, 2, 1)), gt_R[s:e]), axis1=1, axis2=2) - 1) / 2, -1, 1)))
        transl_err = np.linalg.norm(t[s:e] - gt_t[s:e], axis=-1)
        per_seg.append(dict(
            seg=[s, e], n=e - s,
            acc_ot=float(acc_ot(seg_pr, seg_gt).mean()),
            jitter_ot=float(jitter_ot(seg_pr).mean()),
            acc_or_deg=float(acc_or_deg(R[s:e], gt_R[s:e]).mean()),
            jitter_or_deg=float(jitter_or_deg(R[s:e]).mean()),
            rot_err_deg=float(rot_err.mean()),
            transl_err_m=float(transl_err.mean()),
        ))
    overall = {k: float(np.mean([seg[k] for seg in per_seg])) for k in
               ['acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg', 'rot_err_deg', 'transl_err_m']}
    results[name] = dict(per_segment=per_seg, overall=overall)

print(f'=== {SEQ}: FP-level (pre-CoCoNet), occlusion segments only, GT frames ===\n')
print(f'{"metric":14s} {"baseline_spline":>16s} {"track2_v4":>12s} {"change":>10s}')
for k in ['rot_err_deg', 'transl_err_m', 'acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg']:
    b = results['baseline_spline']['overall'][k]
    t2 = results['track2_v4']['overall'][k]
    chg = (t2 - b) / b * 100 if b != 0 else float('nan')
    print(f'{k:14s} {b:16.4f} {t2:12.4f} {chg:+9.1f}%')

out_path = 'experiments/track1_track2_reproduction/track2_hand_attach/chairblack_track2_fplevel_precoconet_metrics.json'
json.dump(results, open(out_path, 'w'), indent=2)
print(f'\nwrote {out_path}')
