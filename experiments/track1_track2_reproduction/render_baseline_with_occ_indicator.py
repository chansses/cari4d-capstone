#!/usr/bin/env python3
"""
Take the already-built clean 3-panel (original/front/side) baseline video and
append a 4th panel that visualizes the real occlusion-detection signal for
that same frame range: the actual FP visibility score (0-1) vs the 0.5
threshold, color-coded CLEAR (green) / OCCLUDED (red), to demonstrate that
detect_occlusion.py's threshold correctly identifies the true occlusion
segment.
"""
import argparse
import json
import os
import sys
sys.path.append(os.getcwd())

import cv2
import imageio
import joblib
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean_video', required=True)
    ap.add_argument('--pth_for_frametimes', required=True)
    ap.add_argument('--fp_pkl', default='data/behave_date03_fresh/fp-hy3d3-unidepth/Date03_Sub03_chairblack_lift_all.pkl')
    ap.add_argument('--segments_json', default='experiments/track1_track2_reproduction/fp_occlusion_interp/data/Date03_Sub03_chairblack_lift_segments.json')
    ap.add_argument('--start_frame', type=int, required=True)
    ap.add_argument('--vis_thres', type=float, default=0.5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    fp = joblib.load(args.fp_pkl)
    vis = fp['visibility'].reshape(-1)
    seg_info = json.load(open(args.segments_json))
    segments = seg_info['segments']

    def in_segment(i):
        return any(a <= i < b for a, b in segments)

    frames = torch.load(args.pth_for_frametimes, weights_only=False, map_location='cpu')['pr']['frames']

    cap = cv2.VideoCapture(args.clean_video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    panel_w = 362
    writer = imageio.get_writer(args.out, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for k in range(n):
        ret, frame = cap.read()
        if not ret:
            break
        i = args.start_frame + k
        v = float(vis[i])
        occluded = v < args.vis_thres
        color = (60, 60, 220) if occluded else (60, 180, 60)  # BGR-ish tuple used consistently as RGB below
        panel = np.full((h, panel_w, 3), color, dtype=np.uint8)

        label = 'OCCLUDED' if occluded else 'CLEAR'
        cv2.putText(panel, label, (60, h // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, f'vis = {v:.2f}', (60, h // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, f'(thres = {args.vis_thres})', (60, h // 2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(panel, '4) occlusion detection', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        # simple vis-score gauge bar
        bar_x0, bar_x1, bar_y = 40, 322, h - 40
        cv2.rectangle(panel, (bar_x0, bar_y - 8), (bar_x1, bar_y + 8), (255, 255, 255), 1)
        fill_x = int(bar_x0 + v * (bar_x1 - bar_x0))
        cv2.rectangle(panel, (bar_x0, bar_y - 8), (fill_x, bar_y + 8), (255, 255, 255), -1)
        thres_x = int(bar_x0 + args.vis_thres * (bar_x1 - bar_x0))
        cv2.line(panel, (thres_x, bar_y - 14), (thres_x, bar_y + 14), (255, 255, 0), 2)

        composite = np.concatenate([frame, panel], axis=1)
        composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
        writer.append_data(composite_rgb)

    writer.close()
    cap.release()
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
