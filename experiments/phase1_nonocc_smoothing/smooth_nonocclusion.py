#!/usr/bin/env python3
"""
Phase 1 of the occlusion-fix plan: light smoothing of the small residual
jitter that's present even OUTSIDE occlusion segments (FP tracking is never
perfectly still-frame-to-frame even when the object is fully visible).

Deliberately the opposite scope of interpolate_object_pose.py: that script
only touches frames INSIDE occlusion segments and leaves everything else
byte-for-byte untouched. This script only touches frames OUTSIDE occlusion
segments (using the same {seq}_segments.json) and leaves the occlusion
segments exactly as interpolate_object_pose.py already produced them -
occlusion handling itself is Phase 2/3, not touched here.

Processes each maximal run of consecutive non-occluded frames (i.e. the
gaps between occlusion segments, and the lead-in/tail-out before the first
/ after the last segment) independently, anchored at the run's own first
frame. This keeps every change strictly local to that run: a smoothing
change never leaks across an occlusion-segment boundary into a segment
whose values interpolate_object_pose.py already computed, and the filter's
input window never straddles into an occlusion segment's (sometimes bad -
see the boundary-extrapolation bug found earlier for a segment touching a
sequence's edge) interpolated values.

Method: Savitzky-Golay (scipy.signal.savgol_filter) - a local polynomial
smoother, NOT an interpolating spline. Unlike make_interp_spline (which
passes exactly through anchor points, appropriate for filling a genuine
gap), this is an APPROXIMATING filter: it fits a low-order polynomial in a
small sliding window and keeps the polynomial's center value, without being
forced through every noisy input sample. That is what "light" means here -
no global optimization, no anchor search, just a small local window,
appropriate for damping single-frame tracking noise without altering the
real underlying motion trend.

Translation: filtered directly within each run (R^3 is a vector space).

Rotation: rotation matrices are NOT a vector space (SO(3) is a manifold),
so savgol can't be applied to absolute R directly - component-wise
smoothing of an ABSOLUTE per-frame rotation vector (log map of R itself)
was tried first and is WRONG: this object's absolute orientation sits close
to the antipodal point (rotation angle near 180 degrees) for most of this
sequence, where the rotation-vector representation is discontinuous, so
smoothing blew up (single-frame changes over 170 degrees). Fixed the way
experiments/rot_smoothness_metrics/metrics.py already does it for its own
(different) purpose: log the FRAME-TO-FRAME RELATIVE rotation instead,
omega(t) = Log(R(t)^T R(t+1)) - always a small vector since consecutive
frames never differ by much, so no antipodal issue - smooth the omega
sequence, then reconstruct absolute rotations by cumulative composition
within the run, R_smooth(a) = R(a) (run's first frame, kept exactly as
input), R_smooth(a+i+1) = R_smooth(a+i) @ Exp(omega_smooth(i)).

Only non-occluded frames are ever modified; occluded-index frames are
copied through unchanged from the input (whatever interpolate_object_pose.py
already put there).

Outlier rejection (--max_step_deg): tested on more sequences, several
"non-occluded" runs turned out to contain single-frame rotation flips of
30-180 degrees even though visibility never dropped - FP itself briefly
mis-tracking a near-symmetric object (suitcase, yogamat, ...), not an
occlusion event. A savgol window straddling one of these treats the flip as
data to fit through, which corrupts every frame in that window, and because
rotation is reconstructed by CUMULATIVE composition within a run, an
uncorrected bad step doesn't stay local - it drifts the rest of the run.
Fix: before smoothing, scan each run's frame-to-frame rotation step size; any
step bigger than --max_step_deg (default 20 degrees - already faster than
plausible hand-held object rotation at 30fps) is treated as untrustworthy and
becomes a hard sub-run boundary, the same way an occlusion-segment boundary
already is. The frame right after such a jump starts a fresh sub-run,
anchored at its own raw value - no savgol window and no cumulative
composition ever crosses that jump. Applied to both translation and rotation
smoothing (same sub-run boundaries for both), since a genuine tracking
glitch usually corrupts both.

This module lives under experiments/phase1_nonocc_smoothing/ (its own
self-contained folder, separate from experiments/fp_occlusion_interp/) and
only READS that folder's data/{seq}_all.pkl and data/{seq}_segments.json -
it does not modify anything under experiments/fp_occlusion_interp/.

Usage:
  python experiments/phase1_nonocc_smoothing/smooth_nonocclusion.py \
      --seq Date03_Sub03_chairblack_lift \
      --interp_pkl experiments/fp_occlusion_interp/data/Date03_Sub03_chairblack_lift_all.pkl \
      --segments_json experiments/fp_occlusion_interp/data/Date03_Sub03_chairblack_lift_segments.json \
      --out_pkl experiments/phase1_nonocc_smoothing/data/Date03_Sub03_chairblack_lift_all_phase1.pkl
"""
import argparse
import copy
import json
import os
import os.path as osp

import joblib
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


def non_occluded_runs(T, segments):
    """[[seg_start, seg_end), ...] occluded segments -> list of (a, b) runs of
    consecutive non-occluded frame indices covering everything else."""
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
    """Split a run into sub-ranges [(a, b), ...] (local indices) such that no
    sub-range contains a frame-to-frame rotation step bigger than
    max_step_deg. The frame right after each such jump starts a new
    sub-range - the jump itself is simply never used as smoothing input."""
    n = len(rotmat_run)
    if n < 2:
        return [(0, n)]
    rel = np.matmul(np.transpose(rotmat_run[:-1], (0, 2, 1)), rotmat_run[1:])  # (n-1, 3, 3)
    step_deg = Rotation.from_matrix(rel).magnitude() * 180 / np.pi  # (n-1,)
    breakpoints = np.where(step_deg > max_step_deg)[0]  # step i = jump from frame i to frame i+1

    subranges = []
    start = 0
    for bp in breakpoints:
        subranges.append((start, bp + 1))
        start = bp + 1
    subranges.append((start, n))
    return subranges


def smooth_run_translation(transl_run, win, polyorder):
    n = len(transl_run)
    if n < 3:
        return transl_run.copy()  # too short to filter meaningfully, leave as-is
    w = min(win, n if n % 2 == 1 else n - 1)
    po = min(polyorder, w - 1)
    return savgol_filter(transl_run, window_length=w, polyorder=po, axis=0)


def smooth_run_rotation(rotmat_run, win, polyorder):
    n = len(rotmat_run)
    if n < 3:
        return rotmat_run.copy()
    # frame-to-frame relative rotation -> so(3) vector (always small, no antipodal issue)
    rel = np.matmul(np.transpose(rotmat_run[:-1], (0, 2, 1)), rotmat_run[1:])  # (n-1, 3, 3)
    omega = Rotation.from_matrix(rel).as_rotvec()  # (n-1, 3), radians

    m = len(omega)
    if m < 3:
        return rotmat_run.copy()  # not enough steps to filter
    w = min(win, m if m % 2 == 1 else m - 1)
    po = min(polyorder, w - 1)
    omega_smooth = savgol_filter(omega, window_length=w, polyorder=po, axis=0)

    # rebuild by cumulative composition, anchored at the run's own first frame
    out = np.empty_like(rotmat_run)
    out[0] = rotmat_run[0]
    steps = Rotation.from_rotvec(omega_smooth).as_matrix()  # (n-1, 3, 3)
    for i in range(m):
        out[i + 1] = out[i] @ steps[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--interp_pkl', required=True, help='the {seq}_all.pkl already produced by interpolate_object_pose.py - occlusion segments in here are left untouched')
    ap.add_argument('--segments_json', required=True)
    ap.add_argument('--out_pkl', required=True)
    ap.add_argument('--window', type=int, default=7, help='savgol window length, frames (must be odd)')
    ap.add_argument('--polyorder', type=int, default=2)
    ap.add_argument('--max_step_deg', type=float, default=20.0,
                     help='frame-to-frame rotation steps bigger than this (degrees) are treated as untrustworthy tracking glitches, not real motion - a hard sub-run boundary is inserted there instead of smoothing through it')
    args = ap.parse_args()

    assert args.window % 2 == 1, '--window must be odd'

    data = joblib.load(args.interp_pkl)
    seg_info = json.load(open(args.segments_json))
    assert seg_info['seq'] == args.seq, f"segments file is for {seg_info['seq']}, not {args.seq}"
    segments = seg_info['segments']

    fp_poses = data['fp_poses'].copy()  # (T, 1, 4, 4) - current best: raw outside segments, spline-interp inside
    T = fp_poses.shape[0]

    runs = non_occluded_runs(T, segments)
    n_occ = T - sum(b - a for a, b in runs)
    print(f'{args.seq}: {T} frames, {n_occ} occluded (left untouched), {len(runs)} non-occluded run(s): {runs}')

    transl = fp_poses[:, 0, :3, 3]   # (T, 3)
    rotmat = fp_poses[:, 0, :3, :3]  # (T, 3, 3)
    new_transl = transl.copy()
    new_rotmat = rotmat.copy()

    total_outlier_jumps = 0
    for a, b in runs:
        sub_bounds = split_by_rotation_outliers(rotmat[a:b], args.max_step_deg)
        if len(sub_bounds) > 1:
            total_outlier_jumps += len(sub_bounds) - 1
            print(f'  run [{a}:{b}]: {len(sub_bounds) - 1} rotation jump(s) > {args.max_step_deg} deg '
                  f'-> split into {len(sub_bounds)} sub-run(s): {[(a + sa, a + sb) for sa, sb in sub_bounds]}')
        for sa, sb in sub_bounds:
            ga, gb = a + sa, a + sb
            new_transl[ga:gb] = smooth_run_translation(transl[ga:gb], args.window, args.polyorder)
            new_rotmat[ga:gb] = smooth_run_rotation(rotmat[ga:gb], args.window, args.polyorder)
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
    out_data['fp_poses_prior'] = data['fp_poses']  # what Phase 1 started from (raw + occlusion-interp), kept for comparison
    out_data['fp_poses'] = new_fp_poses            # Phase 1 result: prior + smoothed non-occluded frames
    out_data['phase1_window'] = args.window
    out_data['phase1_polyorder'] = args.polyorder
    out_data['phase1_nonocc_runs'] = runs
    out_data['phase1_max_step_deg'] = args.max_step_deg
    out_data['phase1_outlier_jumps_excluded'] = total_outlier_jumps

    os.makedirs(osp.dirname(args.out_pkl), exist_ok=True)
    joblib.dump(out_data, args.out_pkl)
    print(f'wrote {args.out_pkl}')


if __name__ == '__main__':
    main()
