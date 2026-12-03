#!/usr/bin/env python3
"""
Track1 explanation figure: consecutive frames as a filmstrip (raw FP / Track1 /
GT / outline overlay) plus frame-to-frame step curves around the same window.

Frames come from the already-rendered 4-column video
(render_raw_vs_new_vs_gt_4col.py --occ_from_raw), so no GPU is needed and the
mesh overlays are the real pipeline render. Video column order:
original | raw FP | Track1 | GT. Video frame i = pose frame i.

Window choice (recorded in the output json): only non-occluded frames with GT
and no raw rotation step above Track1's 20 deg outlier limit; ranked by how
much Track1 reduces the raw rotation step; windows where Track1 is farther from
GT than raw are rejected, as are windows where raw is already far from GT.
"""
import argparse
import json
import os
import os.path as osp
import sys

sys.path.append(os.getcwd())
sys.path.append('experiments/track1_track2_reproduction/track2_hand_attach')

import cv2
import imageio
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from _common import load_seq

RAW, TRACK1, GT = '#F0735A', '#0F6B4F', '#2F6FDE'
INK, MUTED, GRID = '#222222', '#6B6B6B', '#E6E6E3'


def rot_step(R):
    rel = np.matmul(R[:-1].transpose(0, 2, 1), R[1:])
    return Rotation.from_matrix(rel).magnitude() * 180 / np.pi


def rot_err(R, R_gt):
    return Rotation.from_matrix(np.matmul(R_gt.transpose(0, 2, 1), R)).magnitude() * 180 / np.pi


def trans_step(t):
    return np.linalg.norm(np.diff(t, axis=0), axis=-1) * 100


def find_windows(raw_R, t1_R, raw_t, t1_t, gt_R, gt_t, ok, L, max_step, max_raw_err, topk):
    raw_s, t1_s, gt_s = rot_step(raw_R), rot_step(t1_R), rot_step(gt_R)
    e_raw, e_t1 = rot_err(raw_R, gt_R), rot_err(t1_R, gt_R)
    et_raw = np.linalg.norm(raw_t - gt_t, axis=-1) * 100
    et_t1 = np.linalg.norm(t1_t - gt_t, axis=-1) * 100
    cands = []
    # one extra frame on each side so the steps into/out of the window count too
    for a in range(1, len(ok) - L):
        b = a + L
        if not ok[a - 1:b + 1].all() or raw_s[a - 1:b].max() > max_step:
            continue
        r = dict(start=a, end=b,
                 raw_step=float(raw_s[a - 1:b].mean()), track1_step=float(t1_s[a - 1:b].mean()),
                 gt_step=float(gt_s[a - 1:b].mean()),
                 raw_rot_err=float(e_raw[a:b].mean()), track1_rot_err=float(e_t1[a:b].mean()),
                 raw_trans_err_cm=float(et_raw[a:b].mean()), track1_trans_err_cm=float(et_t1[a:b].mean()))
        if r['track1_rot_err'] > r['raw_rot_err'] or r['raw_rot_err'] > max_raw_err:
            continue
        r['gain'] = r['raw_step'] - r['track1_step']
        cands.append(r)
    cands.sort(key=lambda r: -r['gain'])
    picked = []
    for r in cands:
        if all(abs(r['start'] - p['start']) >= 2 * L for p in picked):
            picked.append(r)
        if len(picked) == topk:
            break
    return picked, len(cands)


def read_panels(video, idx):
    """{frame: (orig, raw, track1, gt)} from the 4-column video."""
    reader = imageio.get_reader(video, 'ffmpeg')
    out = {}
    for i in sorted(idx):
        frame = reader.get_data(int(i))
        out[i] = np.split(frame[:, :frame.shape[1] // 4 * 4], 4, axis=1)
    reader.close()
    return out


def overlay_mask(panel, orig):
    d = np.abs(panel.astype(int) - orig.astype(int)).sum(-1) > 90
    d[:60] = False  # burnt-in text label
    m = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # mp4 compression leaves specks around lights/edges: keep the mesh's large parts only
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(area >= 0.08 * area.max())[0] + 1
    return np.isin(lab, keep).astype(np.uint8)


def crop_box(masks, H, W, margin=0.18):
    union = np.any(masks, axis=0)
    ys, xs = np.where(union)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    side = min(side, H, W)
    x = int(np.clip(cx - side // 2, 0, W - side))
    y = int(np.clip(cy - side // 2, 0, H - side))
    return x, y, side


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--pkl', default=None)
    ap.add_argument('--video', default=None)
    ap.add_argument('--n_panels', type=int, default=8)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--context', type=int, default=45, help='frames shown on each side in the curves')
    ap.add_argument('--max_step_deg', type=float, default=20.0)
    ap.add_argument('--max_raw_err', type=float, default=30.0)
    ap.add_argument('--start', type=int, default=None, help='force a window start instead of the top-ranked one')
    ap.add_argument('--out_dir', default='experiments/track1_track2_reproduction/track1_filmstrip')
    args = ap.parse_args()

    E = 'experiments/track1_track2_reproduction'
    pkl = args.pkl or f'{E}/track1_nonocc_smoothing/out/{args.seq}_all_phase1.pkl'
    video = args.video or f'{E}/videos_with_gt/{args.seq}_raw_vs_track1_occraw_vs_gt_4col.mp4'

    data = joblib.load(pkl)
    T = len(data['frames'])
    raw = data['fp_poses_raw'][:, 0]
    t1 = data['fp_poses'][:, 0].copy()
    occ = np.zeros(T, dtype=bool)
    for s, e in data['interp_segments']:
        occ[s:e] = True
        t1[s:e] = raw[s:e]  # same as --occ_from_raw: the video shows raw inside occlusion
    gt = load_seq(args.seq, json.load(open('splits/selected-views-map.json')))
    assert gt['T'] == T, f'GT/FP frame count mismatch: {gt["T"]} vs {T}'
    gt_R, gt_t, has_gt = gt['gt_R'], gt['gt_t'], gt['has_gt']

    raw_R, raw_t, t1_R, t1_t = raw[:, :3, :3], raw[:, :3, 3], t1[:, :3, :3], t1[:, :3, 3]
    # zero-filled GT frames are not valid rotations; they are excluded through `ok`
    gt_R = gt_R.copy()
    gt_R[~has_gt] = np.eye(3)
    ok = has_gt & ~occ
    L = (args.n_panels - 1) * args.stride + 1
    picked, n_cand = find_windows(raw_R, t1_R, raw_t, t1_t, gt_R, gt_t, ok, L,
                                  args.max_step_deg, args.max_raw_err, topk=5)
    print(f'{args.seq}: T={T}, occluded={int(occ.sum())}, no_gt={int((~has_gt).sum())}, candidates={n_cand}')
    for r in picked:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
    assert picked or args.start is not None, 'no window passed the filters'
    start = args.start if args.start is not None else picked[0]['start']
    idx = np.arange(args.n_panels) * args.stride + start
    tag = f'{args.seq}_f{start}_n{args.n_panels}_s{args.stride}'

    panels = read_panels(video, idx)
    H, W = panels[idx[0]][0].shape[:2]
    masks = {i: [overlay_mask(panels[i][c], panels[i][0]) for c in (1, 2, 3)] for i in idx}
    x, y, side = crop_box([m for i in idx for m in masks[i]], H, W)

    def crop(a):
        return a[y:y + side, x:x + side]

    def outlines(i):
        img = np.ascontiguousarray(crop(panels[i][0]).copy())
        for m, col in zip(masks[i], (RAW, TRACK1, GT)):
            cs, _ = cv2.findContours(crop(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, hex_rgb(col), 2, cv2.LINE_AA)
        return img

    rows = [('Raw FP', lambda i: crop(panels[i][1])),
            ('Track1', lambda i: crop(panels[i][2])),
            ('GT', lambda i: crop(panels[i][3])),
            ('Outlines', outlines)]

    n = args.n_panels
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED,
                         'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
    fig = plt.figure(figsize=(1.9 * n + 0.7, 1.9 * len(rows) + 2.9), dpi=170, facecolor='white')
    gs = fig.add_gridspec(len(rows), n, hspace=0.04, wspace=0.03, left=0.065, right=0.985, top=0.965, bottom=0.30)
    gs_bottom = fig.add_gridspec(1, 2, wspace=0.14, left=0.065, right=0.985, top=0.235, bottom=0.075)
    for r, (name, fn) in enumerate(rows):
        for c, i in enumerate(idx):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(fn(i))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f'{i}', fontsize=10, color=MUTED, pad=3)
            if c == 0:
                ax.set_ylabel(name, fontsize=11, color=INK, labelpad=6)

    a = max(start - args.context, 0)
    b = min(idx[-1] + args.context + 1, T)
    series =[('Rotation step (deg/frame)', rot_step, (raw_R, t1_R, gt_R)),
              ('Translation step (cm/frame)', trans_step, (raw_t, t1_t, gt_t))]
    for k, (title, fn, arrs) in enumerate(series):
        ax = fig.add_subplot(gs_bottom[0, k])
        xs = np.arange(a, b - 1) + 0.5
        for arr, col, name, lw, valid in zip(arrs, (RAW, TRACK1, GT), ('Raw FP', 'Track1', 'GT'), (1.6, 2, 1.6),
                                              (np.ones(T, bool), np.ones(T, bool), has_gt)):
            ys = fn(arr)[a:b - 1].astype(float)
            ys[~(valid[a:b - 1] & valid[a + 1:b])] = np.nan
            ys[(occ[a:b - 1] | occ[a + 1:b])] = np.nan
            ax.plot(xs, ys, color=col, lw=lw, solid_capstyle='round', label=name)
        ax.axvspan(start, idx[-1], color='#EDEDEA', zorder=0, lw=0)
        ax.set_title(title, loc='left', fontsize=10, color=INK, pad=4)
        ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=3, frameon=False, fontsize=8.5, borderaxespad=0.1)
        ax.set_xlim(a, b)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelsize=8.5)
        ax.set_xlabel('Frame (shaded = filmstrip; gaps = occlusion or no GT)', fontsize=8.5)

    os.makedirs(args.out_dir, exist_ok=True)
    png = osp.join(args.out_dir, f'{tag}.png')
    fig.savefig(png, facecolor='white')
    info = dict(seq=args.seq, pkl=pkl, video=video, frames=idx.tolist(), crop=[x, y, side],
                fps_note='frame numbers are pose/video indices', candidates=n_cand, top=picked)
    json.dump(info, open(osp.join(args.out_dir, f'{tag}.json'), 'w'), indent=1)
    print(f'wrote {png}')


if __name__ == '__main__':
    main()
