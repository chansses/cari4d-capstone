#!/usr/bin/env python3
"""
Splice Track 1 (non-occlusion Savitzky-Golay smoothing) and Track 2
(occlusion hand-attach) outputs into one FP-level pose array: non-occluded
runs come from the Track 1 pkl, occluded segments come from the Track 2 pkl.

This is pure splicing, no new computation - the two inputs are expected to
already agree everywhere outside each other's scope (both start from the
same raw FP/occlusion-interpolated pkl). Verified via np.allclose in both
directions plus a full [0,T) coverage assert, since an earlier ad-hoc splice
(done inline, not from a saved script) for one sequence this session turned
out to have a real bug - always run this with the checks below rather than
skip them.

Usage:
  python combine_track1_track2.py \
      --track1_pkl <path to Track1 smooth_nonocclusion.py output, has 'phase1_nonocc_runs'> \
      --track2_pkl <path to Track2 hand_attach_v4.py output, has 'interp_segments'> \
      --out_pkl <output path>
"""
import argparse
import os

import joblib
import numpy as np


def combine(track1_pkl_path, track2_pkl_path, out_pkl_path):
    t1 = joblib.load(track1_pkl_path)
    t2 = joblib.load(track2_pkl_path)

    assert t1['frames'] == t2['frames'], (
        f'frame list mismatch between {track1_pkl_path} and {track2_pkl_path} - '
        f'they must be built from the same source sequence/frame set')
    T = len(t1['frames'])

    runs = t1['phase1_nonocc_runs']       # Track 1: non-occluded runs it smoothed
    segs = t2['interp_segments']          # Track 2: occluded segments it filled

    fp_poses = t2['fp_poses'].copy()      # start from Track 2 (has occluded segments right)
    for a, b in runs:
        fp_poses[a:b] = t1['fp_poses'][a:b]   # overwrite non-occluded runs with Track 1's smoothed result

    # verify the splice actually did what it should, both directions
    for a, b in segs:
        assert np.allclose(fp_poses[a:b], t2['fp_poses'][a:b]), f'segment {(a, b)} not preserved from Track 2'
    for a, b in runs:
        assert np.allclose(fp_poses[a:b], t1['fp_poses'][a:b]), f'run {(a, b)} not preserved from Track 1'

    # verify full coverage: every frame must be accounted for by exactly one
    # run or segment, no gaps, no overlaps
    covered = np.zeros(T, dtype=bool)
    for a, b in list(runs) + list(segs):
        assert not covered[a:b].any(), f'overlap detected in range {(a, b)}'
        covered[a:b] = True
    assert covered.all(), f'{int((~covered).sum())} frame(s) not covered by any run or segment'

    out = {
        'frames': t1['frames'],
        'fp_poses': fp_poses,
        'fp_poses_raw': t1['fp_poses_raw'],
        'fp_poses_all': t1.get('fp_poses_all'),
        'fp_best': t1.get('fp_best'),
        'visibility': t1.get('visibility'),
        'vis_thres': t1.get('vis_thres'),
        'interp_segments': segs,
        'phase1_nonocc_runs': runs,
        'interp_report': t2.get('interp_report'),
        'hand_attach_report': t2.get('hand_attach_report'),
        'combined_from': [str(track1_pkl_path), str(track2_pkl_path)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_pkl_path)), exist_ok=True)
    joblib.dump(out, out_pkl_path)
    print(f'combine_track1_track2: splice OK ({len(runs)} non-occ run(s), {len(segs)} occ segment(s), '
          f'{T} frames total) -> wrote {out_pkl_path}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--track1_pkl', required=True)
    ap.add_argument('--track2_pkl', required=True)
    ap.add_argument('--out_pkl', required=True)
    args = ap.parse_args()
    combine(args.track1_pkl, args.track2_pkl, args.out_pkl)
