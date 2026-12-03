#!/usr/bin/env python3
"""
acc_or_deg/jitter_or_deg (custom, no pipeline equivalent) for the Track2-only
+ skip-CoCoNet + Step6-complete result, over the 5 common sequences. The
Step6 output .pth's own 'gt' field is all-identity here (opt_refineout.py
doesn't populate it for this data source), so real GT is loaded the same way
Track2's own FP-level eval did: track2_hand_attach/_common.py's load_seq
(reads output/gt/{seq}.pth directly), matched to the Step6 pth's own
pr['frames'] by frame string (not by raw index - the two frame lists are not
guaranteed to start at the same offset).
"""
import json
import sys
import os

sys.path.append(os.getcwd())
sys.path.append('experiments/rot_smoothness_metrics')
sys.path.append('experiments/track1_track2_reproduction/track2_hand_attach')

import numpy as np
import torch

from metrics import acc_or_deg, jitter_or_deg
from _common import load_seq

SEQS = [
    'Date03_Sub03_chairblack_lift',
    'Date03_Sub03_tablesquare_lift',
    'Date03_Sub04_monitor_move',
    'Date03_Sub05_suitcase',
    'Date03_Sub05_yogamat',
]

PTH_TMPL = ('experiments/skip_coconet_ablation/output_opt_handattach_v4/'
            '{seq}_handattach_v4-hy3d3-{seq}_handattach_v4_skipCN/{seq}.pth')

views_map = json.load(open('splits/selected-views-map.json'))

accs, jits = [], []
for seq in SEQS:
    d = torch.load(PTH_TMPL.format(seq=seq), weights_only=False, map_location='cpu')
    pr_frames = d['pr']['frames']  # e.g. 'Date03_Sub03_chairblack_lift/t0003.000'
    pr_R = d['pr']['pose_abs'][:, :3, :3].numpy()

    seq_data = load_seq(seq, views_map)
    gt_R_all, has_gt_all = seq_data['gt_R'], seq_data['has_gt']
    fp_frames = list(load_seq.__globals__['joblib'].load(
        f'data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl')['frames'])
    frame_to_gtidx = {f: i for i, f in enumerate(fp_frames)}

    T = len(pr_frames)
    gt_R = np.zeros((T, 3, 3)); has_gt = np.zeros(T, dtype=bool)
    for i, f in enumerate(pr_frames):
        short = f.split('/')[-1]
        gi = frame_to_gtidx.get(short)
        if gi is not None and has_gt_all[gi]:
            gt_R[i] = gt_R_all[gi]
            has_gt[i] = True

    idx = np.where(has_gt)[0]
    assert len(idx) > 0, f'{seq}: no matched GT frames'
    s, e = idx.min(), idx.max() + 1
    assert has_gt[s:e].all(), f'{seq}: matched GT frames not contiguous in [{s},{e})'

    a = float(acc_or_deg(pr_R[s:e], gt_R[s:e]).mean())
    j = float(jitter_or_deg(pr_R[s:e]).mean())
    print(f'{seq}: matched GT run [{s}:{e}) n={e - s}, acc_or_deg={a:.3f}, jitter_or_deg={j:.3f}')
    accs.append(a); jits.append(j)

print()
print('avg acc_or_deg (track2_only skipCN, Step6-complete):', float(np.mean(accs)))
print('avg jitter_or_deg (track2_only skipCN, Step6-complete):', float(np.mean(jits)))
