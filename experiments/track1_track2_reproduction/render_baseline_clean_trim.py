#!/usr/bin/env python3
"""
Take the baseline (raw FP, WITH CoCoNet) Step6 render, keep only the first 3
panels (original / front render / side render, drop sil-match + mask),
replace panel 1 with the real clean source-video frame (removing the
red/cyan 2D-keypoint dots baked into the rendered panel 1), inpaint the small
residual cyan dots on panel 2 (front render), and trim to a given frame
index range.
"""
import argparse

import cv2
import imageio
import numpy as np
import torch
import sys, os
sys.path.append(os.getcwd())
from behave_data.video_reader import VideoController


def remove_cyan_dots(panel):
    # dots drawn as cv2.circle(..., (0,255,255), -1) -> pure cyan in RGB;
    # also remove red 2D-keypoint dots (relative-difference threshold to
    # catch anti-aliased dot-edge pixels too, not just the saturated core)
    img = panel.copy()
    cyan_mask = ((img[:, :, 0] < 60) & (img[:, :, 1] > 180) & (img[:, :, 2] > 180)).astype(np.uint8) * 255
    b, g, r = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)  # BGR (frame is cv2-native)
    red_mask = ((r > 110) & (r > g + 35) & (r > b + 25)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(cyan_mask, red_mask)
    if mask.sum() == 0:
        return img
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_video', required=True)
    ap.add_argument('--orig_video', default='data/behave_date03_fresh/videos/Date03_Sub03_chairblack_lift.2.color.mp4')
    ap.add_argument('--pth_for_frametimes', required=True, help='.pth to read the real per-index frame-time strings from')
    ap.add_argument('--start_frame', type=int, required=True)
    ap.add_argument('--end_frame', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    bounds = [0, 362, 724, 1086]  # keep only panel1(orig) | panel2(front) | panel3(side)

    frames = torch.load(args.pth_for_frametimes, weights_only=False, map_location='cpu')['pr']['frames']

    cap = cv2.VideoCapture(args.src_video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    controller = VideoController(args.orig_video)

    writer = imageio.get_writer(args.out, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(args.start_frame, args.end_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        t_query = float(frames[i].split('/')[-1].lstrip('t'))
        actual_time = controller.get_closest_time(t_query)
        clean_orig = controller.get_closest_frame(actual_time)[:, :, :3]
        # resize clean_orig to match panel1's crop size exactly
        p1_w = bounds[1] - bounds[0]
        p1_h = frame.shape[0]
        clean_orig_resized = cv2.resize(np.ascontiguousarray(clean_orig), (p1_w, p1_h))
        clean_orig_resized = cv2.cvtColor(clean_orig_resized, cv2.COLOR_RGB2BGR)

        panel2 = remove_cyan_dots(frame[:, bounds[1]:bounds[2]])
        panel3 = remove_cyan_dots(frame[:, bounds[2]:bounds[3]])

        composite = np.concatenate([clean_orig_resized, panel2, panel3], axis=1)
        composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
        writer.append_data(composite_rgb)

    writer.close()
    cap.release()
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
