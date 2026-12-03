#!/usr/bin/env python3
"""
4-column clean comparison video: (1) the real clean source-video frame
(no keypoint dots baked in, matched by the actual per-frame timestamp - not
a linear-index assumption); (2) the baseline (original CARI4D, WITH CoCoNet)
Step6 render's front-view panel, dot-free; (3) the new pipeline's (Track2
hand-attach v4, WITH CoCoNet) Step6 render's front-view panel, dot-free;
(4) the new pipeline's side-view panel, dot-free.

Built by taking make_6panel_baseline_compare.py's "insert baseline front
panel as column 2" idea, then dropping the trailing sil-match/mask panels
(user only wants orig/baseline-front/new-front/new-side) and replacing the
native rendered "original" panel - which has red/blue 2D-keypoint dots
baked in - with a real clean frame, same technique already verified for
render_baseline_clean_trim.py. Front/side panels keep their real dots
removed via color-threshold + cv2.inpaint (extends the single-color
(cyan) version used earlier to the two real dot colors found in these
renders: near-pure red ~(BGR 0-90,0-80,150-255) and a blue-purple
~(BGR 150-230,0-90,50-100)).

Usage:
  python experiments/track1_track2_reproduction/render_baseline_vs_v4_withCoCoNet_4col.py \
      --baseline_video output/opt/cari4d-release+step031397_postproc-hy3d3-postproc/Date03_Sub03_chairblack_lift+step003000.mp4 \
      --new_video experiments/track1_track2_reproduction/out_step6_v4_withCoCoNet/cari4d-release+step031397_Date03_Sub03_chairblack_lift_v4_withCoCoNet-hy3d3-Date03_Sub03_chairblack_lift_v4_withCoCoNet/Date03_Sub03_chairblack_lift+step003000.mp4 \
      --new_pth experiments/track1_track2_reproduction/out_step6_v4_withCoCoNet/cari4d-release+step031397_Date03_Sub03_chairblack_lift_v4_withCoCoNet-hy3d3-Date03_Sub03_chairblack_lift_v4_withCoCoNet/Date03_Sub03_chairblack_lift.pth \
      --orig_video data/behave_date03_fresh/videos/Date03_Sub03_chairblack_lift.2.color.mp4 \
      --out experiments/track1_track2_reproduction/Date03_Sub03_chairblack_lift_baseline_vs_v4_withCoCoNet_4col.mp4
"""
import argparse
import os
import sys

sys.path.append(os.getcwd())

import cv2
import imageio
import numpy as np
import torch

from behave_data.video_reader import VideoController

BOUNDS = [0, 362, 724, 1086, 1415, 1744]  # orig|front|side|sil-match|mask


def remove_dots(panel):
    # disabled per user request - keep the native red/blue 2D-keypoint dots visible
    return panel.copy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline_video', required=True)
    ap.add_argument('--new_video', required=True)
    ap.add_argument('--new_pth', required=True, help='.pth to read real per-frame timestamps from (pr[\"frames\"])')
    ap.add_argument('--orig_video', default='data/behave_date03_fresh/videos/Date03_Sub03_chairblack_lift.2.color.mp4')
    ap.add_argument('--start_frame', type=int, default=0)
    ap.add_argument('--end_frame', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    frames = torch.load(args.new_pth, weights_only=False, map_location='cpu')['pr']['frames']

    cap_b = cv2.VideoCapture(args.baseline_video)
    cap_n = cv2.VideoCapture(args.new_video)
    n_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
    n_n = int(cap_n.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(n_b, n_n, len(frames))
    end_frame = args.end_frame if args.end_frame is not None else n - 1
    print(f'baseline frames={n_b}, new frames={n_n}, pth frames={len(frames)}, using [{args.start_frame},{end_frame}]')

    controller = VideoController(args.orig_video)

    cap_b.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    cap_n.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = imageio.get_writer(args.out, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(args.start_frame, end_frame + 1):
        ret_b, fb = cap_b.read()
        ret_n, fn = cap_n.read()
        if not ret_b or not ret_n:
            break
        assert fb.shape[1] == BOUNDS[-1] and fn.shape[1] == BOUNDS[-1], \
            f'unexpected frame width at {i}: baseline={fb.shape}, new={fn.shape}'

        frame_str = frames[i]
        t_query = float(frame_str.split('/')[-1].lstrip('t'))
        actual_time = controller.get_closest_time(t_query)
        clean_orig = controller.get_closest_frame(actual_time)[:, :, :3]
        p1_w = BOUNDS[1] - BOUNDS[0]
        p1_h = fn.shape[0]
        clean_orig_resized = cv2.resize(np.ascontiguousarray(clean_orig), (p1_w, p1_h))
        clean_orig_resized = cv2.cvtColor(clean_orig_resized, cv2.COLOR_RGB2BGR)

        baseline_front = remove_dots(fb[:, BOUNDS[1]:BOUNDS[2]])
        new_front = remove_dots(fn[:, BOUNDS[1]:BOUNDS[2]])
        new_side = remove_dots(fn[:, BOUNDS[2]:BOUNDS[3]])

        composite = np.concatenate([clean_orig_resized, baseline_front, new_front, new_side], axis=1)
        composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
        writer.append_data(composite_rgb)

        if (i - args.start_frame) % 200 == 0:
            print(f'{i}/{end_frame} rendered')

    writer.close()
    cap_b.release()
    cap_n.release()
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
