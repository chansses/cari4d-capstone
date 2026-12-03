#!/usr/bin/env python3
"""4-column comparison video: Original | Baseline | Track->CoCoNet (preCC) | CoCoNet->Track (postCC).

Same technique as experiments/track1_track2_reproduction/render_baseline_vs_v4_withCoCoNet_4col.py
(kept unchanged): each result column is the front-view panel cut from that Step6 run's own
+step003000.mp4 render (BOUNDS[1]:BOUNDS[2]); the original column is the clean source frame matched by
timestamp via behave_data.video_reader.VideoController. A 30px label bar is added on top of each column.

Usage (repo root):
  python experiments/track_post_coconet/render_4col_pre_post.py --seq SEQ --kid K --baseline_dir DIR \
      --precc_dir DIR --postcc_dir DIR --out OUT.mp4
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

BOUNDS = [0, 362, 724, 1086, 1415, 1744]  # orig|front|side|sil-match|mask (same as the existing renderer)
LABELS = ['Original', 'Baseline (FP->CoCoNet->3.4)', 'Track->CoCoNet->3.4', 'CoCoNet->Track->3.4']


def label_bar(text, w, h=30):
    bar = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--kid', required=True)
    ap.add_argument('--baseline_dir', required=True)
    ap.add_argument('--precc_dir', required=True)
    ap.add_argument('--postcc_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()
    seq = args.seq

    frames = torch.load(f'{args.postcc_dir}/{seq}.pth', weights_only=False, map_location='cpu')['pr']['frames']
    frames_pre = torch.load(f'{args.precc_dir}/{seq}.pth', weights_only=False, map_location='cpu')['pr']['frames']
    assert list(frames) == list(frames_pre), f'preCC/postCC frame lists differ: {len(frames_pre)} vs {len(frames)}'

    caps = [cv2.VideoCapture(f'{d}/{seq}+step003000.mp4') for d in (args.baseline_dir, args.precc_dir, args.postcc_dir)]
    counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
    n = min(counts + [len(frames)])
    print(f'{seq}: render frames baseline/preCC/postCC={counts}, pth frames={len(frames)}, using {n}')

    controller = VideoController(f'data/behave_date03_fresh/videos/{seq}.{args.kid}.color.mp4')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = imageio.get_writer(args.out, 'FFMPEG', fps=args.fps, macro_block_size=None)
    pw = BOUNDS[2] - BOUNDS[1]
    header = np.concatenate([label_bar(t, pw) for t in LABELS], axis=1)

    for i in range(n):
        imgs = []
        for c in caps:
            ret, f = c.read()
            assert ret and f.shape[1] == BOUNDS[-1], f'bad frame {i}'
            imgs.append(f)
        t_query = float(frames[i].split('/')[-1].lstrip('t'))
        orig = controller.get_closest_frame(controller.get_closest_time(t_query))[:, :, :3]
        orig = cv2.cvtColor(cv2.resize(np.ascontiguousarray(orig), (pw, imgs[0].shape[0])), cv2.COLOR_RGB2BGR)
        row = np.concatenate([orig] + [f[:, BOUNDS[1]:BOUNDS[2]] for f in imgs], axis=1)
        comp = np.concatenate([header, row], axis=0)
        writer.append_data(cv2.cvtColor(comp, cv2.COLOR_BGR2RGB))
        if i % 300 == 0:
            print(f'{i}/{n}', flush=True)

    writer.close()
    for c in caps:
        c.release()
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
