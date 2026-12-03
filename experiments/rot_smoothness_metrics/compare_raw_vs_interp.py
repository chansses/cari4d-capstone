#!/usr/bin/env python3
"""
Measure whether experiments/fp_occlusion_interp/interpolate_object_pose.py's
occlusion-only interpolation actually improves object-pose smoothness,
using acc_ot/jitter_ot (translation - metrics.py Section 1, a VERBATIM copy
of tools/eval_normalize.py's own code, see test_verbatim_equivalence.py for
a runnable proof it's bit-for-bit identical) and acc_or/jitter_or (rotation
- metrics.py Section 2, new, no equivalent exists elsewhere in the repo).

Only reads existing outputs, does not modify or import anything under
tools/, learning/, or experiments/fp_occlusion_interp/:
  - experiments/fp_occlusion_interp/data/{seq}_all.pkl (raw + interpolated
    FP object poses, 'fp_poses_raw' / 'fp_poses', plus 'interp_segments')
  - output/gt/{seq}.pth (mocap GT, complete/gap-free even where the video
    itself is occluded)

Report structure (three SEPARATE evaluations, not one merged table):
  1. Full-sequence evaluation using RAW (non-interpolated) poses only.
  2. Full-sequence evaluation using INTERPOLATED poses only.
  3. Occluded-segment-frames-only evaluation, raw vs interp side by side
     (the frames interpolation actually changed).
(1) and (2) are each a complete, standalone report over every frame in the
sequence, exactly as if raw FP and interpolated FP were two independent
"methods" being evaluated - not restricted to the occluded frames. (3) is
an additional, separate breakdown restricted to just the segments that
differ.

Usage:
  python experiments/rot_smoothness_metrics/compare_raw_vs_interp.py \
      --seq Date03_Sub03_chairblack_lift
"""
import argparse
import json
import os
import os.path as osp

import joblib
import numpy as np
import torch

from metrics import acc_ot, jitter_ot, acc_or_deg, jitter_or_deg


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.array(x)


def compute_all_metrics(pose_abs_pr_torch, R_pr, gt_pose_abs_torch, gt_R):
    """Full per-frame (T,) arrays for all four metrics - index-aligned to
    frames, nothing sliced yet."""
    return {
        'acc_ot_m': acc_ot(pose_abs_pr_torch, gt_pose_abs_torch),
        'jitter_ot_m': jitter_ot(pose_abs_pr_torch),
        'acc_or_deg': acc_or_deg(R_pr, gt_R),
        'jitter_or_deg': jitter_or_deg(R_pr),
    }


def summary_stats(arr):
    return {'mean': float(arr.mean()), 'max': float(arr.max())}


def print_block(title, metrics_dict):
    print(f'--- {title} ---')
    for name, arr in metrics_dict.items():
        s = summary_stats(arr)
        print(f'  {name:16s} mean={s["mean"]:.4f}  max={s["max"]:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--interp_pkl', default=None, help='defaults to experiments/fp_occlusion_interp/data/{seq}_all.pkl')
    ap.add_argument('--gt_root', default='output/gt')
    ap.add_argument('--out_dir', default='experiments/rot_smoothness_metrics/results')
    args = ap.parse_args()

    interp_pkl = args.interp_pkl or f'experiments/fp_occlusion_interp/data/{args.seq}_all.pkl'
    data = joblib.load(interp_pkl)
    frames = list(data['frames'])
    T = len(frames)
    raw_pose = np.ascontiguousarray(data['fp_poses_raw'][:, 0])   # (T,4,4)
    new_pose = np.ascontiguousarray(data['fp_poses'][:, 0])       # (T,4,4)
    segments = data['interp_segments']
    occ_mask = np.zeros(T, dtype=bool)
    for s, e in segments:
        occ_mask[s:e] = True

    gt = torch.load(osp.join(args.gt_root, f'{args.seq}.pth'), map_location='cpu', weights_only=False)['gt']
    gt_idx = {f.split('/')[-1]: i for i, f in enumerate(gt['frames'])}

    # GT should be complete, but guard against edge trims rather than
    # crashing or silently dropping frames from the middle (which would
    # break the finite-difference contiguity the accel/jitter math needs).
    frame_in_gt = np.array([f in gt_idx for f in frames])
    if not frame_in_gt.all():
        valid = np.where(frame_in_gt)[0]
        lo, hi = int(valid.min()), int(valid.max())
        assert frame_in_gt[lo:hi + 1].all(), \
            'GT coverage has a gap in the MIDDLE of the sequence (not just at the ends) - unsafe to finite-difference through it'
        dropped = T - (hi + 1 - lo)
        print(f'WARNING: {dropped}/{T} frames missing from GT at the sequence ends only; trimming to [{lo}:{hi+1}]')
        frames = frames[lo:hi + 1]
        raw_pose, new_pose = raw_pose[lo:hi+1], new_pose[lo:hi+1]
        occ_mask = occ_mask[lo:hi+1]
        T = len(frames)

    gt_ii = np.array([gt_idx[f] for f in frames])
    gt_pose = to_np(gt['pose_abs'])[gt_ii]  # (T,4,4)

    raw_pose_t, new_pose_t, gt_pose_t = (torch.from_numpy(x).float() for x in (raw_pose, new_pose, gt_pose))
    raw_R, new_R, gt_R = raw_pose[:, :3, :3], new_pose[:, :3, :3], gt_pose[:, :3, :3]

    raw_full = compute_all_metrics(raw_pose_t, raw_R, gt_pose_t, gt_R)
    interp_full = compute_all_metrics(new_pose_t, new_R, gt_pose_t, gt_R)

    print(f'=== {args.seq}: {T} frames, {int(occ_mask.sum())} occluded ({occ_mask.mean()*100:.1f}%) ===\n')

    print('===== 1) FULL-SEQUENCE evaluation - RAW (no interpolation) =====')
    print_block('all frames', raw_full)
    print()
    print('===== 2) FULL-SEQUENCE evaluation - INTERPOLATED =====')
    print_block('all frames', interp_full)
    print()
    print('===== 3) OCCLUDED-SEGMENT FRAMES ONLY - raw vs interpolated =====')
    if occ_mask.any():
        print_block('raw, occluded frames only', {k: v[occ_mask] for k, v in raw_full.items()})
        print_block('interp, occluded frames only', {k: v[occ_mask] for k, v in interp_full.items()})
    else:
        print('  (no occluded frames in this sequence)')

    results = {
        'seq': args.seq,
        'num_frames': T,
        'num_occluded_frames': int(occ_mask.sum()),
        'full_sequence': {
            'raw': {k: summary_stats(v) for k, v in raw_full.items()},
            'interp': {k: summary_stats(v) for k, v in interp_full.items()},
        },
        'occluded_frames_only': {
            'raw': {k: summary_stats(v[occ_mask]) for k, v in raw_full.items()} if occ_mask.any() else None,
            'interp': {k: summary_stats(v[occ_mask]) for k, v in interp_full.items()} if occ_mask.any() else None,
        },
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = osp.join(args.out_dir, f'{args.seq}_rot_smoothness.json')
    json.dump(results, open(out_path, 'w'), indent=2)
    print(f'\nwrote {out_path}')


if __name__ == '__main__':
    main()
