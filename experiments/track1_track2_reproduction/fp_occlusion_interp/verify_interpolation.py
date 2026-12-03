#!/usr/bin/env python3
"""
Verify that occlusion-aware interpolation actually helps, before spending
time running it through CoCoNet + optimization.

Two things get checked, raw FP vs interpolated FP, both against real GT
(output/gt/{seq}.pth, which is complete/continuous - it's mocap-derived, so
occlusion in the video does not create gaps in it):

1. Accuracy at the occluded frames: |pred - gt| translation, geodesic
   rotation error. If interpolation is doing its job, this should drop
   relative to the raw (jittery/wrong) FP estimate in those frames.
2. Smoothness (jitter) over the WHOLE sequence: second-derivative
   (acceleration) of translation and rotation, the same style of metric
   eval_normalize.py's acc_ot/jitter_ot use. This should drop everywhere,
   not just inside the segments, since a smooth interpolated segment also
   removes the sharp accel spikes AT the segment's boundaries.

Also writes a plot (translation components + per-frame rotation step) with
the occlusion segments shaded, so the fix can be checked visually.

Usage:
  python experiments/fp_occlusion_interp/verify_interpolation.py \
      --seq Date03_Sub03_suitcase_lift \
      --fp_root data/behave_date03_fresh/fp-hy3d3-unidepth \
      --interp_pkl experiments/fp_occlusion_interp/data/Date03_Sub03_suitcase_lift_all.pkl \
      --out_dir experiments/fp_occlusion_interp/verify
"""
import argparse
import json
import os
import os.path as osp

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.array(x)


def geodesic_deg(R1, R2):
    rel = np.matmul(np.transpose(R1, (0, 2, 1)), R2)
    ang = Rotation.from_matrix(rel).magnitude() * 180 / np.pi
    return ang


def accel(x):
    """second finite difference, per-frame norm - a simple jitter proxy"""
    a = x[:-2] - 2 * x[1:-1] + x[2:]
    return np.linalg.norm(a.reshape(len(a), -1), axis=-1)


def rot_accel_deg(rotmats):
    """analogous jitter proxy for rotations: angle between consecutive
    relative-rotation steps"""
    rel = np.matmul(np.transpose(rotmats[:-1], (0, 2, 1)), rotmats[1:])  # (T-1,3,3) frame-to-frame rotation
    step_deg = Rotation.from_matrix(rel).magnitude() * 180 / np.pi       # (T-1,) angular step size
    return np.abs(step_deg[1:] - step_deg[:-1])                          # (T-2,) change in step size = "jerk"-like


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--fp_root', default='data/behave_date03_fresh/fp-hy3d3-unidepth')
    ap.add_argument('--interp_pkl', required=True)
    ap.add_argument('--gt_root', default='output/gt')
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    raw_fp = joblib.load(osp.join(args.fp_root, f'{args.seq}_all.pkl'))
    interp = joblib.load(args.interp_pkl)
    segments = interp['interp_segments']
    frames = raw_fp['frames']

    raw_t = raw_fp['fp_poses'][:, 0, :3, 3]
    raw_R = raw_fp['fp_poses'][:, 0, :3, :3]
    new_t = interp['fp_poses'][:, 0, :3, 3]
    new_R = interp['fp_poses'][:, 0, :3, :3]

    os.makedirs(args.out_dir, exist_ok=True)

    # --- 1. accuracy vs GT, restricted to occluded frames ---
    gt = torch.load(osp.join(args.gt_root, f'{args.seq}.pth'), map_location='cpu', weights_only=False)['gt']
    gt_frames = gt['frames']
    gt_idx = {f.split('/')[-1]: i for i, f in enumerate(gt_frames)}
    gt_obj_t = to_np(gt['pose_abs'])[..., :3, 3]
    gt_obj_R = to_np(gt['pose_abs'])[..., :3, :3]

    occ_mask = np.zeros(len(frames), dtype=bool)
    for s, e in segments:
        occ_mask[s:e] = True
    occ_idx = np.where(occ_mask)[0]
    occ_idx = np.array([i for i in occ_idx if frames[i] in gt_idx])
    gt_ii = np.array([gt_idx[frames[i]] for i in occ_idx])

    if len(occ_idx) > 0:
        raw_err_t = np.linalg.norm(raw_t[occ_idx] - gt_obj_t[gt_ii], axis=-1)
        new_err_t = np.linalg.norm(new_t[occ_idx] - gt_obj_t[gt_ii], axis=-1)
        raw_err_r = geodesic_deg(gt_obj_R[gt_ii], raw_R[occ_idx])
        new_err_r = geodesic_deg(gt_obj_R[gt_ii], new_R[occ_idx])
        print(f'=== accuracy vs GT, occluded frames only (n={len(occ_idx)}) ===')
        print(f'translation |pred-gt|: raw mean={raw_err_t.mean():.4f} max={raw_err_t.max():.4f}  ->  interp mean={new_err_t.mean():.4f} max={new_err_t.max():.4f}')
        print(f'rotation geodesic deg: raw mean={raw_err_r.mean():.1f} max={raw_err_r.max():.1f}  ->  interp mean={new_err_r.mean():.1f} max={new_err_r.max():.1f}')
    else:
        print('no GT-matched occluded frames found')

    # --- 2. smoothness/jitter over the whole sequence ---
    raw_acc_t = accel(raw_t)
    new_acc_t = accel(new_t)
    raw_jerk_r = rot_accel_deg(raw_R)
    new_jerk_r = rot_accel_deg(new_R)
    print(f'=== whole-sequence smoothness (translation accel norm) ===')
    print(f'raw: mean={raw_acc_t.mean():.5f} max={raw_acc_t.max():.5f}  ->  interp: mean={new_acc_t.mean():.5f} max={new_acc_t.max():.5f}')
    print(f'=== whole-sequence smoothness (rotation step-change, deg) ===')
    print(f'raw: mean={raw_jerk_r.mean():.3f} max={raw_jerk_r.max():.3f}  ->  interp: mean={new_jerk_r.mean():.3f} max={new_jerk_r.max():.3f}')

    summary = {
        'seq': args.seq,
        'num_occluded_frames': int(len(occ_idx)),
        'accuracy_occluded_frames': ({
            'transl_raw_mean': float(raw_err_t.mean()), 'transl_raw_max': float(raw_err_t.max()),
            'transl_interp_mean': float(new_err_t.mean()), 'transl_interp_max': float(new_err_t.max()),
            'rot_raw_mean_deg': float(raw_err_r.mean()), 'rot_raw_max_deg': float(raw_err_r.max()),
            'rot_interp_mean_deg': float(new_err_r.mean()), 'rot_interp_max_deg': float(new_err_r.max()),
        } if len(occ_idx) > 0 else None),
        'smoothness_whole_seq': {
            'transl_accel_raw_mean': float(raw_acc_t.mean()), 'transl_accel_raw_max': float(raw_acc_t.max()),
            'transl_accel_interp_mean': float(new_acc_t.mean()), 'transl_accel_interp_max': float(new_acc_t.max()),
            'rot_jerk_raw_mean_deg': float(raw_jerk_r.mean()), 'rot_jerk_raw_max_deg': float(raw_jerk_r.max()),
            'rot_jerk_interp_mean_deg': float(new_jerk_r.mean()), 'rot_jerk_interp_max_deg': float(new_jerk_r.max()),
        },
    }
    json.dump(summary, open(osp.join(args.out_dir, f'{args.seq}_verify_summary.json'), 'w'), indent=2)

    # --- 3. plot ---
    T = len(frames)
    x = np.arange(T)
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    labels = ['x', 'y', 'z']
    for d in range(3):
        axes[0].plot(x, raw_t[:, d], '--', alpha=0.5, label=f'raw {labels[d]}')
    axes[0].set_prop_cycle(None)
    for d in range(3):
        axes[0].plot(x, new_t[:, d], '-', label=f'interp {labels[d]}')
    axes[0].set_ylabel('object translation (m)')
    axes[0].legend(ncol=6, fontsize=8)

    step_deg_raw = np.zeros(T)
    step_deg_new = np.zeros(T)
    rel_raw = np.matmul(np.transpose(raw_R[:-1], (0, 2, 1)), raw_R[1:])
    rel_new = np.matmul(np.transpose(new_R[:-1], (0, 2, 1)), new_R[1:])
    step_deg_raw[1:] = Rotation.from_matrix(rel_raw).magnitude() * 180 / np.pi
    step_deg_new[1:] = Rotation.from_matrix(rel_new).magnitude() * 180 / np.pi
    axes[1].plot(x, step_deg_raw, '--', alpha=0.6, label='raw frame-to-frame rotation step (deg)')
    axes[1].plot(x, step_deg_new, '-', label='interp frame-to-frame rotation step (deg)')
    axes[1].set_ylabel('rotation step (deg)')
    axes[1].legend(fontsize=8)

    vis = np.array(raw_fp.get('visibility', np.ones(T))).reshape(-1)
    axes[2].plot(x, vis, color='gray')
    axes[2].axhline(0.5, color='red', linestyle=':')
    axes[2].set_ylabel('FP visibility')

    acc_plot_raw = np.zeros(T); acc_plot_raw[1:-1] = raw_acc_t
    acc_plot_new = np.zeros(T); acc_plot_new[1:-1] = new_acc_t
    axes[3].plot(x, acc_plot_raw, '--', alpha=0.6, label='raw translation accel')
    axes[3].plot(x, acc_plot_new, '-', label='interp translation accel')
    axes[3].set_ylabel('accel (jitter proxy)')
    axes[3].set_xlabel('frame index')
    axes[3].legend(fontsize=8)

    for ax in axes:
        for s, e in segments:
            ax.axvspan(s, e, color='orange', alpha=0.15)

    fig.suptitle(f'{args.seq}: occlusion-aware FP interpolation (shaded = interpolated segments)')
    fig.tight_layout()
    outp = osp.join(args.out_dir, f'{args.seq}_before_after.png')
    fig.savefig(outp, dpi=130)
    print(f'saved plot to {outp}')


if __name__ == '__main__':
    main()
