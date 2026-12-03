#!/usr/bin/env python3
"""
Occlusion-aware object-pose smoothing for FoundationPose (Step 4c) output.

Only touches frames inside the occlusion segments found by
detect_occlusion.py - frames FP was already confident about are left
untouched. Does not modify anything under data/ or prep/; reads the existing
{seq}_all.pkl and writes a new one under experiments/fp_occlusion_interp/data/.

Translation is interpolated with a cubic B-spline
(scipy.interpolate.make_interp_spline, k=3): fit on the reliable
(visibility >= vis_thres) anchor frames around each segment, evaluated at
the occluded frame indices.

Rotation is interpolated with scipy.spatial.transform.RotationSpline - a
C2 cubic spline on SO(3) (the rotational analogue of a cubic B-spline: it
interpolates a sequence of rotations with continuous angular velocity/
acceleration, avoiding the axis snapping you get from nearest-frame holds
or naive slerp chains).

Both are *interpolating* splines (they pass exactly through the anchor
points), so segment boundaries are guaranteed to connect smoothly to the
untouched frames on either side - there is no seam to "miss". Anchor
windows are grown outward from each segment until there are enough
reliable frames to fit a cubic spline (>=4), so short segments near the
very start/end of a clip still get a well-posed fit.

Usage:
  python experiments/fp_occlusion_interp/interpolate_object_pose.py \
      --seq Date03_Sub03_suitcase_lift \
      --fp_root data/behave_date03_fresh/fp-hy3d3-unidepth \
      --segments_json experiments/fp_occlusion_interp/data/Date03_Sub03_suitcase_lift_segments.json \
      --out_pkl experiments/fp_occlusion_interp/data/Date03_Sub03_suitcase_lift_all.pkl
"""
import argparse
import copy
import json
import os
import os.path as osp

import joblib
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation, RotationSpline

MIN_ANCHORS = 4  # cubic spline needs >= degree+1 points


def grow_anchor_window(good_mask, seg_start, seg_end, context, min_anchors):
    """Expand [seg_start-context, seg_end+context) outward until it contains
    at least min_anchors good (non-occluded) frames on EACH side of the
    segment, or we hit the array bounds."""
    T = len(good_mask)
    left, right = seg_start, seg_end
    while True:
        left = max(0, seg_start - context)
        right = min(T, seg_end + context)
        left_anchors = good_mask[left:seg_start].sum()
        right_anchors = good_mask[seg_end:right].sum()
        if (left_anchors >= min_anchors and right_anchors >= min_anchors) or (left == 0 and right == T):
            break
        context += 15
    return left, right


def interpolate_segment(times, transl, rotmats, good_mask, seg_start, seg_end, context=30):
    """Returns (interp_transl, interp_rotmats) for frames [seg_start, seg_end)."""
    T = len(times)
    left, right = grow_anchor_window(good_mask, seg_start, seg_end, context, MIN_ANCHORS)

    anchor_idx = np.array([i for i in range(left, right) if good_mask[i]])
    if len(anchor_idx) < MIN_ANCHORS:
        # pathological case (whole neighbourhood occluded) - fall back to
        # whatever good frames exist anywhere in the sequence, nearest first
        all_good = np.where(good_mask)[0]
        order = np.argsort(np.abs(all_good - (seg_start + seg_end) / 2))
        anchor_idx = np.sort(all_good[order[:max(MIN_ANCHORS, 6)]])

    anchor_t = times[anchor_idx]
    query_idx = np.arange(seg_start, seg_end)
    query_t = times[query_idx]

    # translation: cubic B-spline, exact interpolation at anchors
    spline_t = make_interp_spline(anchor_t, transl[anchor_idx], k=min(3, len(anchor_idx) - 1))
    interp_transl = spline_t(query_t)

    # rotation: cubic spline on SO(3)
    rs = RotationSpline(anchor_t, Rotation.from_matrix(rotmats[anchor_idx]))
    interp_rot = rs(query_t).as_matrix()

    return interp_transl, interp_rot, anchor_idx, (left, right)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--fp_root', default='data/behave_date03_fresh/fp-hy3d3-unidepth')
    ap.add_argument('--segments_json', required=True)
    ap.add_argument('--out_pkl', required=True)
    ap.add_argument('--context', type=int, default=30, help='initial number of frames of context on each side of a segment to look for anchors')
    args = ap.parse_args()

    fp_data = joblib.load(osp.join(args.fp_root, f'{args.seq}_all.pkl'))
    seg_info = json.load(open(args.segments_json))
    assert seg_info['seq'] == args.seq, f"segments file is for {seg_info['seq']}, not {args.seq}"
    segments = seg_info['segments']
    vis = np.array(seg_info['visibility'])
    vis_thres = seg_info['vis_thres']
    good_mask = vis >= vis_thres

    fp_poses = fp_data['fp_poses'].copy()  # (T, 1, 4, 4)
    T = fp_poses.shape[0]
    assert T == len(vis), f'fp_poses has {T} frames but segments file has {len(vis)}'
    times = np.arange(T, dtype=np.float64)

    transl_all = fp_poses[:, 0, :3, 3].copy()      # (T, 3)
    rotmat_all = fp_poses[:, 0, :3, :3].copy()     # (T, 3, 3)

    new_transl = transl_all.copy()
    new_rotmat = rotmat_all.copy()

    report = []
    for seg_start, seg_end in segments:
        interp_transl, interp_rot, anchor_idx, window = interpolate_segment(
            times, transl_all, rotmat_all, good_mask, seg_start, seg_end, context=args.context)
        new_transl[seg_start:seg_end] = interp_transl
        new_rotmat[seg_start:seg_end] = interp_rot

        # continuity check: how far is the interpolated curve, evaluated one
        # frame past each boundary, from the untouched real data there?
        pre_gap = post_gap = None
        if seg_start > 0:
            pre_gap = float(np.linalg.norm(new_transl[seg_start] - transl_all[seg_start - 1]))
        if seg_end < T:
            post_gap = float(np.linalg.norm(new_transl[seg_end - 1] - transl_all[seg_end]))

        report.append({
            'segment': [int(seg_start), int(seg_end)],
            'anchor_window': [int(window[0]), int(window[1])],
            'num_anchors': int(len(anchor_idx)),
            'boundary_transl_step_pre': pre_gap,
            'boundary_transl_step_post': post_gap,
        })
        print(f'segment [{seg_start}:{seg_end}]: {len(anchor_idx)} anchors from window {window}, '
              f'boundary steps pre={pre_gap} post={post_gap}')

    new_fp_poses = fp_poses.copy()
    new_fp_poses[:, 0, :3, 3] = new_transl
    new_fp_poses[:, 0, :3, :3] = new_rotmat

    out_data = copy.deepcopy(fp_data)
    out_data['fp_poses'] = new_fp_poses
    out_data['fp_poses_raw'] = fp_data['fp_poses']  # keep the original around for comparison/rollback
    out_data['interp_segments'] = segments
    out_data['interp_report'] = report

    os.makedirs(osp.dirname(args.out_pkl), exist_ok=True)
    joblib.dump(out_data, args.out_pkl)
    print(f'wrote interpolated FP output to {args.out_pkl}')


if __name__ == '__main__':
    main()
