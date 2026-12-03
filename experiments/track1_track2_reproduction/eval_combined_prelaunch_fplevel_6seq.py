#!/usr/bin/env python3
"""
FP-level (pre-CoCoNet/Step5/Step6) full metric comparison for the COMBINED
(Track1 non-occlusion smoothing + Track2 occlusion hand-attach) pose vs the
single shared "before either track" baseline: fp_occlusion_interp's own
fp_poses (raw FP outside occlusion segments, occlusion-only spline inside
them) - this is literally what both Track1 (smooth_nonocclusion.py) and
Track2 (hand_attach_v4.py) start FROM, so it is the correct "before"
reference for the combined result across the WHOLE sequence, not just one
track's scope.

Unlike the Track1-only (non-occluded runs) and Track2-only (occlusion
segments) FP-level evals, this one covers the full timeline: metrics are
computed over every maximal contiguous run of GT-covered frames (length >=
MIN_LEN_FOR_SMOOTHNESS for acc/jitter), pooled across the sequence.

Reuses experiments/rot_smoothness_metrics/metrics.py and
track2_hand_attach/_common.py's load_seq - no metric math reimplemented.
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
MIN_LEN_FOR_SMOOTHNESS = 4

views_map = json.load(open('splits/selected-views-map.json'))


def to_pose_abs(R, t):
    T = len(R)
    pose = np.tile(np.eye(4, dtype=np.float32), (T, 1, 1))
    pose[:, :3, :3] = R
    pose[:, :3, 3] = t
    return torch.from_numpy(pose).float()


def contiguous_true_runs(mask):
    runs = []
    i = 0
    T = len(mask)
    while i < T:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < T and mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    return runs


all_results = {}
for seq in SEQS:
    baseline_pkl = joblib.load(f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{seq}_all.pkl')
    combined_pkl = joblib.load(f'experiments/track1_track2_reproduction/out_combined/{seq}_all_v4combined.pkl')
    assert baseline_pkl['frames'] == combined_pkl['frames']

    d = load_seq(seq, views_map)
    gt_R, gt_t, has_gt = d['gt_R'], d['gt_t'], d['has_gt']

    base_R = baseline_pkl['fp_poses'][:, 0, :3, :3]; base_t = baseline_pkl['fp_poses'][:, 0, :3, 3]
    comb_R = combined_pkl['fp_poses'][:, 0, :3, :3]; comb_t = combined_pkl['fp_poses'][:, 0, :3, 3]

    runs = contiguous_true_runs(has_gt)
    seq_result = {}
    for name, R, t in [('baseline', base_R, base_t), ('combined_v4', comb_R, comb_t)]:
        acc_pool, transl_pool = [], []
        smooth_per_run = []
        for s, e in runs:
            rot_err = np.degrees(np.arccos(np.clip(
                (np.trace(np.matmul(np.transpose(R[s:e], (0, 2, 1)), gt_R[s:e]), axis1=1, axis2=2) - 1) / 2, -1, 1)))
            transl_err = np.linalg.norm(t[s:e] - gt_t[s:e], axis=-1)
            acc_pool.append(rot_err); transl_pool.append(transl_err)
            if e - s >= MIN_LEN_FOR_SMOOTHNESS:
                seg_pr = to_pose_abs(R[s:e], t[s:e])
                seg_gt = to_pose_abs(gt_R[s:e], gt_t[s:e])
                smooth_per_run.append(dict(
                    acc_ot=float(acc_ot(seg_pr, seg_gt).mean()),
                    jitter_ot=float(jitter_ot(seg_pr).mean()),
                    acc_or_deg=float(acc_or_deg(R[s:e], gt_R[s:e]).mean()),
                    jitter_or_deg=float(jitter_or_deg(R[s:e]).mean()),
                ))
        overall = {
            'rot_err_deg': float(np.concatenate(acc_pool).mean()) if acc_pool else None,
            'transl_err_m': float(np.concatenate(transl_pool).mean()) if transl_pool else None,
        }
        if smooth_per_run:
            overall.update({k: float(np.mean([p[k] for p in smooth_per_run])) for k in
                             ['acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg']})
        seq_result[name] = overall
    seq_result['n_gt_runs'] = len(runs)
    all_results[seq] = seq_result
    print(f'{seq}: {len(runs)} contiguous GT run(s), {int(has_gt.sum())}/{len(has_gt)} GT-covered frames')

keys = ['rot_err_deg', 'transl_err_m', 'acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg']
print(f'\n{"metric":14s} {"baseline":>12s} {"combined_v4":>14s} {"change":>10s} {"n_seqs":>8s}')
avg = {'baseline': {}, 'combined_v4': {}}
for k in keys:
    seqs_with_k = [s for s in SEQS if all_results[s]['baseline'].get(k) is not None and all_results[s]['combined_v4'].get(k) is not None]
    b = float(np.mean([all_results[s]['baseline'][k] for s in seqs_with_k]))
    c = float(np.mean([all_results[s]['combined_v4'][k] for s in seqs_with_k]))
    avg['baseline'][k] = b; avg['combined_v4'][k] = c
    chg = (c - b) / b * 100 if b != 0 else float('nan')
    print(f'{k:14s} {b:12.4f} {c:14.4f} {chg:+9.1f}% {len(seqs_with_k):8d}')

out_path = 'experiments/track1_track2_reproduction/combined_v4_fplevel_precoconet_metrics_6seq.json'
json.dump({'per_seq': all_results, 'average': avg}, open(out_path, 'w'), indent=2)
print(f'\nwrote {out_path}')
