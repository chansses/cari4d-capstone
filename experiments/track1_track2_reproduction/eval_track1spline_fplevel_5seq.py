#!/usr/bin/env python3
"""
Same FP-level (pre-CoCoNet) methodology as eval_combined_prelaunch_fplevel_6seq.py
(full contiguous GT run, occluded+non-occluded pooled together - matching how
the official baseline eval_normalize.py evaluates, not split by occlusion
status), but for Track1-ONLY (non-occlusion Savitzky-Golay smoothing;
occlusion segments left exactly as the shared fp_occlusion_interp baseline,
untouched), restricted to the 5 sequences that have Step5+Step6-complete
results for ALL FOUR methods (baseline/Track1-only/Track2-only/combined) so
later stages stay directly comparable: chairblack_lift, tablesquare_lift,
monitor_move, suitcase(Sub05), yogamat. (chairwood_lift is excluded here
only because it lacks a Track1-only+CoCoNet+Step6 result, not because its
Track1 FP-level pose is unavailable - it is, but keeping this eval and the
later Step6-complete one on the same 5-seq set avoids reintroducing the
seq-set-mismatch problem already found once this session.)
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
    track1_pkl = joblib.load(f'experiments/phase1_nonocc_smoothing/data/{seq}_all_phase1_spline.pkl')
    assert baseline_pkl['frames'] == track1_pkl['frames']

    d = load_seq(seq, views_map)
    gt_R, gt_t, has_gt = d['gt_R'], d['gt_t'], d['has_gt']

    base_R = baseline_pkl['fp_poses'][:, 0, :3, :3]; base_t = baseline_pkl['fp_poses'][:, 0, :3, 3]
    t1_R = track1_pkl['fp_poses'][:, 0, :3, :3]; t1_t = track1_pkl['fp_poses'][:, 0, :3, 3]

    runs = contiguous_true_runs(has_gt)
    seq_result = {}
    for name, R, t in [('baseline', base_R, base_t), ('track1_spline', t1_R, t1_t)]:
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
print(f'\n{"metric":14s} {"baseline":>12s} {"track1_spline":>14s} {"change":>10s} {"n_seqs":>8s}')
avg = {'baseline': {}, 'track1_spline': {}}
for k in keys:
    seqs_with_k = [s for s in SEQS if all_results[s]['baseline'].get(k) is not None and all_results[s]['track1_spline'].get(k) is not None]
    b = float(np.mean([all_results[s]['baseline'][k] for s in seqs_with_k]))
    t1 = float(np.mean([all_results[s]['track1_spline'][k] for s in seqs_with_k]))
    avg['baseline'][k] = b; avg['track1_spline'][k] = t1
    chg = (t1 - b) / b * 100 if b != 0 else float('nan')
    print(f'{k:14s} {b:12.4f} {t1:14.4f} {chg:+9.1f}% {len(seqs_with_k):8d}')

out_path = 'experiments/track1_track2_reproduction/track1spline_fplevel_precoconet_metrics_5seq.json'
json.dump({'per_seq': all_results, 'average': avg}, open(out_path, 'w'), indent=2)
print(f'\nwrote {out_path}')
