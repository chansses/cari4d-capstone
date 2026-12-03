#!/usr/bin/env python3
"""
Same FP-level (pre-CoCoNet) Track2-vs-baseline comparison as
eval_track2_prelaunch_fplevel.py, generalized to all 6 sequences and
averaged. Segments with incomplete GT coverage are skipped (can't compute
acc/jitter over a non-contiguous GT run); sequences with zero GT-covered
segments (monitor_move, suitcase) are reported but excluded from the
cross-sequence average.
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

SEQS = [
    'Date03_Sub03_chairblack_lift',
    'Date03_Sub04_chairwood_lift',
    'Date03_Sub03_tablesquare_lift',
    'Date03_Sub04_monitor_move',
    'Date03_Sub05_suitcase',
    'Date03_Sub05_yogamat',
]

views_map = json.load(open('splits/selected-views-map.json'))


def to_pose_abs(R, t):
    T = len(R)
    pose = np.tile(np.eye(4, dtype=np.float32), (T, 1, 1))
    pose[:, :3, :3] = R
    pose[:, :3, 3] = t
    return torch.from_numpy(pose).float()


all_results = {}
for seq in SEQS:
    spline = joblib.load(f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{seq}_all.pkl')
    ha = joblib.load(f'experiments/track1_track2_reproduction/track2_hand_attach/out/{seq}_all_handattach_v4.pkl')
    seg_info = json.load(open(f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{seq}_segments.json'))
    segments = seg_info['segments']

    d = load_seq(seq, views_map)
    gt_R, gt_t, has_gt = d['gt_R'], d['gt_t'], d['has_gt']

    spline_R = spline['fp_poses'][:, 0, :3, :3]; spline_t = spline['fp_poses'][:, 0, :3, 3]
    ha_R = ha['fp_poses'][:, 0, :3, :3]; ha_t = ha['fp_poses'][:, 0, :3, 3]

    seq_result = {}
    n_gt_segments = 0
    n_smooth_segments = 0
    MIN_LEN_FOR_SMOOTHNESS = 4  # jitter_ot needs T>=4 (uses [3:],[:-3]); shorter segments produce empty/NaN
    for name, R, t in [('baseline_spline', spline_R, spline_t), ('track2_v4', ha_R, ha_t)]:
        per_seg_acc = []  # rot_err_deg / transl_err_m: any GT-covered segment, any length
        per_seg_smooth = []  # acc_ot/jitter_ot/acc_or_deg/jitter_or_deg: need length >= MIN_LEN_FOR_SMOOTHNESS
        for s, e in segments:
            if not has_gt[s:e].all():
                continue
            rot_err = np.degrees(np.arccos(np.clip(
                (np.trace(np.matmul(np.transpose(R[s:e], (0, 2, 1)), gt_R[s:e]), axis1=1, axis2=2) - 1) / 2, -1, 1)))
            transl_err = np.linalg.norm(t[s:e] - gt_t[s:e], axis=-1)
            per_seg_acc.append(dict(rot_err_deg=float(rot_err.mean()), transl_err_m=float(transl_err.mean())))
            if e - s >= MIN_LEN_FOR_SMOOTHNESS:
                seg_pr = to_pose_abs(R[s:e], t[s:e])
                seg_gt = to_pose_abs(gt_R[s:e], gt_t[s:e])
                per_seg_smooth.append(dict(
                    acc_ot=float(acc_ot(seg_pr, seg_gt).mean()),
                    jitter_ot=float(jitter_ot(seg_pr).mean()),
                    acc_or_deg=float(acc_or_deg(R[s:e], gt_R[s:e]).mean()),
                    jitter_or_deg=float(jitter_or_deg(R[s:e]).mean()),
                ))
        n_gt_segments = len(per_seg_acc)
        n_smooth_segments = len(per_seg_smooth)
        overall = {}
        if per_seg_acc:
            overall.update({k: float(np.mean([p[k] for p in per_seg_acc])) for k in ['rot_err_deg', 'transl_err_m']})
        if per_seg_smooth:
            overall.update({k: float(np.mean([p[k] for p in per_seg_smooth])) for k in
                             ['acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg']})
        seq_result[name] = overall if overall else None
    seq_result['n_gt_segments'] = n_gt_segments
    seq_result['n_smooth_segments'] = n_smooth_segments
    all_results[seq] = seq_result
    status = f'{n_gt_segments} GT-covered segment(s)' if n_gt_segments else 'NO GT-covered segments (excluded from avg)'
    print(f'{seq}: {status}')

keys = ['rot_err_deg', 'transl_err_m', 'acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg']
usable_seqs = [s for s in SEQS if all_results[s]['n_gt_segments'] > 0]
print(f'\nAveraging over sequences with GT-covered occlusion segments (per-metric, some seqs lack long-enough segments for acc/jitter):\n')

print(f'{"metric":14s} {"baseline_spline":>16s} {"track2_v4":>12s} {"change":>10s} {"n_seqs":>8s}')
avg = {'baseline_spline': {}, 'track2_v4': {}}
for k in keys:
    seqs_with_k = [s for s in usable_seqs if all_results[s]['baseline_spline'] and k in all_results[s]['baseline_spline']]
    b_vals = [all_results[s]['baseline_spline'][k] for s in seqs_with_k]
    t_vals = [all_results[s]['track2_v4'][k] for s in seqs_with_k]
    b = float(np.mean(b_vals)); t2 = float(np.mean(t_vals))
    avg['baseline_spline'][k] = b
    avg['track2_v4'][k] = t2
    chg = (t2 - b) / b * 100 if b != 0 else float('nan')
    print(f'{k:14s} {b:16.4f} {t2:12.4f} {chg:+9.1f}% {len(seqs_with_k):8d}')

out_path = 'experiments/track1_track2_reproduction/track2_hand_attach/track2_fplevel_precoconet_metrics_6seq.json'
json.dump({'per_seq': all_results, 'average_over_gt_segments': avg, 'usable_seqs': usable_seqs}, open(out_path, 'w'), indent=2)
print(f'\nwrote {out_path}')
