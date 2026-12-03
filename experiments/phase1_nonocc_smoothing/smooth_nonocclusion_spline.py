#!/usr/bin/env python3
"""
Phase 1 alternative: same scope and structure as smooth_nonocclusion.py (only
touches non-occluded frames, same run-splitting and rotation-outlier
rejection), but the filter itself is a SMOOTHING spline
(scipy.interpolate.UnivariateSpline with s > 0) instead of Savitzky-Golay.

Both are "approximating" (not forced through every noisy sample) - the
difference is HOW they approximate:
  - Savitzky-Golay: local, a small sliding window's least-squares polynomial,
    evaluated only at that window's center. Cheap, simple, no global fit.
  - Smoothing spline: global (per run), a single piecewise-cubic curve fit
    over the whole run at once, trading off closeness-to-data against
    curve smoothness via a penalty controlled by `s`. More principled
    continuity (C2 by construction) but a heavier, less local computation,
    and `s` is a less intuitive knob than window/polyorder.

`s` (per scipy's own recommended heuristic, s ~ m * sigma^2 where m is the
number of points and sigma is the noise standard deviation) is estimated
automatically per run+axis from the data itself: the median absolute
deviation of the run's second finite difference is a robust noise-level
estimate (a smooth real trajectory's second difference is small; a noisy
one's is large and closely tracks the per-frame jitter amplitude) - so no
manual tuning is needed to compare fairly against smooth_nonocclusion.py's
window/polyorder choice.

Rotation handled exactly like smooth_nonocclusion.py: frame-to-frame
relative rotation -> so(3) vector (always small, no antipodal issue) ->
smooth each of the 3 components with a UnivariateSpline -> cumulative
composition back to absolute rotation, anchored at the run's first frame.

Usage:
  python experiments/phase1_nonocc_smoothing/smooth_nonocclusion_spline.py \
      --seq Date03_Sub03_chairblack_lift \
      --interp_pkl experiments/fp_occlusion_interp/data/Date03_Sub03_chairblack_lift_all.pkl \
      --segments_json experiments/fp_occlusion_interp/data/Date03_Sub03_chairblack_lift_segments.json \
      --out_pkl experiments/phase1_nonocc_smoothing/data/Date03_Sub03_chairblack_lift_all_phase1_spline.pkl
"""
import argparse
import copy
import json
import os
import os.path as osp

import joblib
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.spatial.transform import Rotation


def non_occluded_runs(T, segments):
    occ_mask = np.zeros(T, dtype=bool)
    for s, e in segments:
        occ_mask[s:e] = True
    runs = []
    i = 0
    while i < T:
        if occ_mask[i]:
            i += 1
            continue
        j = i
        while j < T and not occ_mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    return runs


def split_by_rotation_outliers(rotmat_run, max_step_deg):
    n = len(rotmat_run)
    if n < 2:
        return [(0, n)]
    rel = np.matmul(np.transpose(rotmat_run[:-1], (0, 2, 1)), rotmat_run[1:])
    step_deg = Rotation.from_matrix(rel).magnitude() * 180 / np.pi
    breakpoints = np.where(step_deg > max_step_deg)[0]

    subranges = []
    start = 0
    for bp in breakpoints:
        subranges.append((start, bp + 1))
        start = bp + 1
    subranges.append((start, n))
    return subranges


def _auto_s(y, factor):
    """scipy's own recommended heuristic: s ~ m * sigma^2. sigma estimated
    robustly from the 2nd finite difference (small for smooth signals, large
    for jittery ones), via MAD -> std conversion (1.4826 * MAD ~= std for
    Gaussian-ish noise)."""
    m = len(y)
    if m < 5:
        return 0.0
    d2 = y[:-2] - 2 * y[1:-1] + y[2:]
    mad = np.median(np.abs(d2 - np.median(d2)))
    sigma = 1.4826 * mad
    return factor * m * (sigma ** 2)


def smooth_run_translation_spline(transl_run, factor):
    n = len(transl_run)
    if n < 5:
        return transl_run.copy()  # too short for a meaningful k=3 spline fit
    t = np.arange(n, dtype=np.float64)
    out = np.empty_like(transl_run)
    for d in range(3):
        y = transl_run[:, d]
        s = _auto_s(y, factor)
        spl = UnivariateSpline(t, y, k=3, s=s)
        out[:, d] = spl(t)
    return out


def smooth_run_rotation_spline(rotmat_run, factor):
    n = len(rotmat_run)
    if n < 5:
        return rotmat_run.copy()
    rel = np.matmul(np.transpose(rotmat_run[:-1], (0, 2, 1)), rotmat_run[1:])
    omega = Rotation.from_matrix(rel).as_rotvec()  # (n-1, 3), radians

    m = len(omega)
    if m < 5:
        return rotmat_run.copy()
    t = np.arange(m, dtype=np.float64)
    omega_smooth = np.empty_like(omega)
    for d in range(3):
        y = omega[:, d]
        s = _auto_s(y, factor)
        spl = UnivariateSpline(t, y, k=3, s=s)
        omega_smooth[:, d] = spl(t)

    out = np.empty_like(rotmat_run)
    out[0] = rotmat_run[0]
    steps = Rotation.from_rotvec(omega_smooth).as_matrix()
    for i in range(m):
        out[i + 1] = out[i] @ steps[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--interp_pkl', required=True)
    ap.add_argument('--segments_json', required=True)
    ap.add_argument('--out_pkl', required=True)
    ap.add_argument('--smooth_factor', type=float, default=1.0,
                     help='multiplier on the auto-estimated s = m*sigma^2 (1.0 = scipy\'s own recommended heuristic, unscaled)')
    ap.add_argument('--max_step_deg', type=float, default=20.0)
    args = ap.parse_args()

    data = joblib.load(args.interp_pkl)
    seg_info = json.load(open(args.segments_json))
    assert seg_info['seq'] == args.seq, f"segments file is for {seg_info['seq']}, not {args.seq}"
    segments = seg_info['segments']

    fp_poses = data['fp_poses'].copy()
    T = fp_poses.shape[0]

    runs = non_occluded_runs(T, segments)
    n_occ = T - sum(b - a for a, b in runs)
    print(f'{args.seq}: {T} frames, {n_occ} occluded (left untouched), {len(runs)} non-occluded run(s): {runs}')

    transl = fp_poses[:, 0, :3, 3]
    rotmat = fp_poses[:, 0, :3, :3]
    new_transl = transl.copy()
    new_rotmat = rotmat.copy()

    total_outlier_jumps = 0
    for a, b in runs:
        sub_bounds = split_by_rotation_outliers(rotmat[a:b], args.max_step_deg)
        if len(sub_bounds) > 1:
            total_outlier_jumps += len(sub_bounds) - 1
            print(f'  run [{a}:{b}]: {len(sub_bounds) - 1} rotation jump(s) > {args.max_step_deg} deg -> {len(sub_bounds)} sub-run(s)')
        for sa, sb in sub_bounds:
            ga, gb = a + sa, a + sb
            new_transl[ga:gb] = smooth_run_translation_spline(transl[ga:gb], args.smooth_factor)
            new_rotmat[ga:gb] = smooth_run_rotation_spline(rotmat[ga:gb], args.smooth_factor)
    print(f'{total_outlier_jumps} outlier rotation jump(s) excluded from smoothing across all runs')

    non_occ_idx = np.concatenate([np.arange(a, b) for a, b in runs]) if runs else np.array([], dtype=int)
    max_change_transl = float(np.linalg.norm(new_transl[non_occ_idx] - transl[non_occ_idx], axis=-1).max())
    rel = np.matmul(np.transpose(rotmat[non_occ_idx], (0, 2, 1)), new_rotmat[non_occ_idx])
    max_change_rot_deg = float((Rotation.from_matrix(rel).magnitude() * 180 / np.pi).max())
    print(f'max change at a non-occluded frame: translation={max_change_transl:.4f}m, rotation={max_change_rot_deg:.2f}deg')

    new_fp_poses = fp_poses.copy()
    new_fp_poses[:, 0, :3, 3] = new_transl
    new_fp_poses[:, 0, :3, :3] = new_rotmat

    out_data = copy.deepcopy(data)
    out_data['fp_poses_prior'] = data['fp_poses']
    out_data['fp_poses'] = new_fp_poses
    out_data['phase1_method'] = 'smoothing_spline'
    out_data['phase1_smooth_factor'] = args.smooth_factor
    out_data['phase1_nonocc_runs'] = runs
    out_data['phase1_max_step_deg'] = args.max_step_deg
    out_data['phase1_outlier_jumps_excluded'] = total_outlier_jumps

    os.makedirs(osp.dirname(args.out_pkl), exist_ok=True)
    joblib.dump(out_data, args.out_pkl)
    print(f'wrote {args.out_pkl}')


if __name__ == '__main__':
    main()
