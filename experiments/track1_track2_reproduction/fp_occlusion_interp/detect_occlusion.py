#!/usr/bin/env python3
"""
Find occlusion segments in a FoundationPose (Step 4c) output, using the
per-frame 'visibility' score that fp_hy3d_2dir.py/fp_filter_2dir.py already
saves to {seq}_all.pkl. This does NOT touch the original pipeline - it only
reads that existing file.

A segment is a contiguous run of frames whose visibility drops below
--vis_thres. Segments shorter than --min_len are merged into their
neighbours (too short to be a real occlusion event, more likely noise), and
segments closer than --merge_gap frames apart are merged into one, since
back-to-back short dips are usually the same physical occlusion event.

Usage:
  python experiments/fp_occlusion_interp/detect_occlusion.py \
      --seq Date03_Sub03_suitcase_lift \
      --fp_root data/behave_date03_fresh/fp-hy3d3-unidepth \
      --out_json experiments/fp_occlusion_interp/data/Date03_Sub03_suitcase_lift_segments.json
"""
import argparse
import json
import os
import os.path as osp

import joblib
import numpy as np


def find_segments(low_mask):
    """contiguous runs of True in a 1D bool array -> list of [start, end) """
    segments = []
    in_seg = False
    start = None
    for i, v in enumerate(low_mask):
        if v and not in_seg:
            start = i
            in_seg = True
        elif not v and in_seg:
            segments.append([start, i])
            in_seg = False
    if in_seg:
        segments.append([start, len(low_mask)])
    return segments


def merge_close(segments, merge_gap):
    if len(segments) == 0:
        return segments
    merged = [segments[0]]
    for s, e in segments[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--fp_root', default='data/behave_date03_fresh/fp-hy3d3-unidepth')
    ap.add_argument('--vis_thres', type=float, default=0.5, help='frames with visibility below this are considered occluded')
    ap.add_argument('--min_len', type=int, default=2, help='drop occlusion segments shorter than this many frames (likely noise)')
    ap.add_argument('--merge_gap', type=int, default=3, help='merge segments separated by fewer than this many good frames')
    ap.add_argument('--out_json', required=True)
    args = ap.parse_args()

    fp_data = joblib.load(osp.join(args.fp_root, f'{args.seq}_all.pkl'))
    vis = fp_data['visibility'].reshape(-1)  # (T,)
    frames = fp_data['frames']
    T = len(vis)

    low_mask = vis < args.vis_thres
    segments = find_segments(low_mask)
    segments = [s for s in segments if s[1] - s[0] >= args.min_len]
    segments = merge_close(segments, args.merge_gap)

    total_occluded_frames = sum(e - s for s, e in segments)
    print(f'{args.seq}: {T} frames, {len(segments)} occlusion segment(s), '
          f'{total_occluded_frames} frames occluded ({100*total_occluded_frames/T:.1f}%)')
    for s, e in segments:
        seg_vis = vis[s:e]
        print(f'  frames [{s}:{e}] ({e-s} frames, t={frames[s]}..{frames[e-1]}), '
              f'visibility min={seg_vis.min():.3f} mean={seg_vis.mean():.3f}')

    out = {
        'seq': args.seq,
        'vis_thres': args.vis_thres,
        'min_len': args.min_len,
        'merge_gap': args.merge_gap,
        'num_frames': T,
        'segments': segments,  # [[start, end), ...] half-open, frame indices into fp_data arrays
        'visibility': vis.tolist(),
    }
    os.makedirs(osp.dirname(args.out_json), exist_ok=True)
    json.dump(out, open(args.out_json, 'w'), indent=2)
    print(f'saved segments to {args.out_json}')


if __name__ == '__main__':
    main()
