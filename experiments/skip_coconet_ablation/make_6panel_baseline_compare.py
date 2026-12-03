#!/usr/bin/env python3
"""
Insert the baseline (WITH-CoCoNet) Step6 render's "front view" panel as a new
2nd column into the new pipeline's own 5-panel Step6 render
(orig | front | side | sil-match | mask), producing a 6-panel video:
    orig | baseline-front | new-front | new-side | sil-match | mask
so the baseline result sits directly next to the original video, immediately
followed by the corresponding new-pipeline panels for direct comparison.

Panel boundaries in the native opt_refineout.py render (verified against the
actual rendering code in learning/training/opt_refineout.py's `optimize()`
video-writing block): for a (336, 1744, 3) frame, boundaries are
[0, 362, 724, 1086, 1415, 1744] -> panel widths [362, 362, 362, 329, 329].
Both videos must come from the same source video (same crop/resize), which
holds for same-sequence baseline vs new-pipeline renders.

Usage:
  python experiments/skip_coconet_ablation/make_6panel_baseline_compare.py \
      --baseline output/opt/cari4d-release+step031397_postproc-hy3d3-postproc/Date03_Sub03_chairblack_lift+step003000.mp4 \
      --new experiments/skip_coconet_ablation/v4_results/Date03_Sub03_chairblack_lift/opt/Date03_Sub03_chairblack_lift+step003000.mp4 \
      --out experiments/skip_coconet_ablation/v4_results/Date03_Sub03_chairblack_lift/Date03_Sub03_chairblack_lift_6panel_baseline_vs_v4.mp4
"""
import argparse

import cv2
import imageio
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    cap_b = cv2.VideoCapture(args.baseline)
    cap_n = cv2.VideoCapture(args.new)
    n_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
    n_n = int(cap_n.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(n_b, n_n)
    print(f'baseline frames: {n_b}, new frames: {n_n}, using {n}')

    writer = imageio.get_writer(args.out, 'FFMPEG', fps=args.fps, macro_block_size=None)
    bounds = [0, 362, 724, 1086, 1415, 1744]

    i = 0
    while i < n:
        ret_b, fb = cap_b.read()
        ret_n, fn = cap_n.read()
        if not ret_b or not ret_n:
            break
        assert fb.shape[1] == bounds[-1] and fn.shape[1] == bounds[-1], \
            f'unexpected frame width at frame {i}: baseline={fb.shape}, new={fn.shape}'
        baseline_front = fb[:, bounds[1]:bounds[2]]
        composite = np.concatenate([
            fn[:, bounds[0]:bounds[1]],   # original video (from new-pipeline render, identical source video)
            baseline_front,                 # baseline front render (inserted)
            fn[:, bounds[1]:bounds[2]],   # new-pipeline front render
            fn[:, bounds[2]:bounds[3]],   # new-pipeline side render
            fn[:, bounds[3]:bounds[4]],   # new-pipeline sil-match viz
            fn[:, bounds[4]:bounds[5]],   # new-pipeline mask viz
        ], axis=1)
        composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
        writer.append_data(composite_rgb)
        i += 1
        if i % 200 == 0:
            print(f'{i}/{n}')

    writer.close()
    cap_b.release()
    cap_n.release()
    print(f'wrote {args.out} ({i} frames)')


if __name__ == '__main__':
    main()
