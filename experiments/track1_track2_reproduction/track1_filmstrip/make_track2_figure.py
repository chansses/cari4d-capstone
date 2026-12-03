#!/usr/bin/env python3
"""
Track2 explanation figure: the object as a new rigid leaf of the SMPL kinematic
tree. Top: tree schematic. Middle: real frames (raw FP / Track2 / GT) across one
occlusion segment, with the FK skeleton, wrist axes and wrist-object link drawn
on the Track2 row. Bottom: visibility + anchors, and error to GT.

Anchors and the chosen wrist come from hand_attach_v4.propagate_segment itself
(its printed report is parsed), and the recomputed poses are compared to the
stored Track2 pkl so the figure cannot drift from the real result.
CPU only: frames come from the rendered 4-column video.
"""
import argparse
import contextlib
import io
import json
import os
import os.path as osp
import re
import sys

sys.path.append(os.getcwd())
sys.path.append('experiments/track1_track2_reproduction/track2_hand_attach')
sys.path.append('experiments/track1_track2_reproduction/track1_filmstrip')

import cv2
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

import hand_attach_v4 as ha
from _common import load_seq
from behave_data.utils import get_intrinsics_unified
from lib_smpl import get_smpl
from make_filmstrip import RAW, TRACK1, GT, INK, MUTED, GRID, rot_err, overlay_mask, crop_box, read_panels, hex_rgb

TRACK2 = TRACK1  # the video draws the corrected pose in green for both tracks
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CHAIN = {0: [0, 3, 6, 9, 13, 16, 18, 20], 1: [0, 3, 6, 9, 14, 17, 19, 21]}  # 0=L, 1=R wrist
CHAIN_NAMES = ['Pelvis\n(root)', 'Spine1', 'Spine2', 'Spine3', 'Collar', 'Shoulder', 'Elbow', 'Wrist']
BEHAVE_W = 2048


def project(K, p):
    p = np.asarray(p, dtype=float)
    uv = (K @ p.T).T
    return uv[..., :2] / uv[..., 2:3]


def joints_at(seq, kid, idx):
    """Same SMPL call as hand_attach_v4.compute_wrist_fk."""
    nlf = joblib.load(f'data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl')
    k = nlf['kids'].index(kid)
    smpl = get_smpl(nlf['gender'], hands=True, num_betas=nlf['betas'].shape[-1])
    f = np.asarray(idx)
    with torch.no_grad():
        out = smpl(torch.from_numpy(nlf['poses'][f, k].astype(np.float32)),
                   betas=torch.from_numpy(nlf['betas'][f, k].astype(np.float32)),
                   transl=torch.from_numpy(nlf['transls'][f, k].astype(np.float32)), ret_glb_rot=True)
    return dict(zip(idx, out[1].numpy()))


def draw_tree_overlay(img, off, K, joints, wi, wrist_R, wrist_t, obj_t):
    """Skeleton, highlighted wrist chain, wrist axes, wrist-object link (crop-space)."""
    ox, oy = off
    uv = project(K, joints[:22]) - [ox, oy]

    def P(q):
        return tuple(int(round(v * 8)) for v in q)  # 3 fractional bits for smooth lines

    for j, p in enumerate(PARENTS):
        if p >= 0:
            cv2.line(img, P(uv[j]), P(uv[p]), (235, 235, 235), 2, cv2.LINE_AA, 3)
    chain = CHAIN[wi]
    for a, b in zip(chain[:-1], chain[1:]):
        cv2.line(img, P(uv[a]), P(uv[b]), hex_rgb('#FFD24A'), 4, cv2.LINE_AA, 3)
    for j in chain:
        cv2.circle(img, P(uv[j]), 5 << 3, hex_rgb('#FFD24A'), -1, cv2.LINE_AA, 3)
    w2 = project(K, wrist_t) - [ox, oy]
    o2 = project(K, obj_t) - [ox, oy]
    # dashed wrist -> object link: the new, fixed edge of the tree
    n = int(max(np.linalg.norm(o2 - w2) / 14, 2))
    for s in range(0, n, 2):
        cv2.line(img, P(w2 + (o2 - w2) * s / n), P(w2 + (o2 - w2) * (s + 1) / n),
                 (255, 255, 255), 4, cv2.LINE_AA, 3)
    cv2.circle(img, P(o2), 7 << 3, (255, 255, 255), -1, cv2.LINE_AA, 3)
    for c, col in enumerate([(255, 80, 80), (80, 255, 80), (90, 150, 255)]):
        tip = project(K, wrist_t + wrist_R[:, c] * 0.10) - [ox, oy]
        cv2.line(img, P(w2), P(tip), col, 3, cv2.LINE_AA, 3)


def schematic(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 10); ax.axis('off')
    n = len(CHAIN_NAMES)
    w, h, y = 7.4, 3.8, 3.9
    xs = [1 + i * 9.1 for i in range(n)]

    def box(x, name, fc, ec, ls='-', lw=1.0, width=w):
        ax.add_patch(FancyBboxPatch((x, y), width, h, boxstyle='round,pad=0,rounding_size=0.7',
                                    fc=fc, ec=ec, lw=lw, ls=ls))
        ax.text(x + width / 2, y + h / 2, name, ha='center', va='center', fontsize=9, color=INK)

    for x, name in zip(xs, CHAIN_NAMES):
        box(x, name, '#F4F4F1', MUTED)
    for x in xs[:-1]:
        ax.annotate('', (x + 9.1, y + h / 2), (x + w, y + h / 2), arrowprops=dict(arrowstyle='->', color=MUTED, lw=1.1))
    ox = xs[-1] + 11.5
    box(ox, 'Object\n(new leaf)', '#E5F1EC', TRACK2, ls='--', lw=1.6, width=9.0)
    ax.annotate('', (ox, y + h / 2), (xs[-1] + w, y + h / 2),
                arrowprops=dict(arrowstyle='->', color=TRACK2, lw=1.8, ls='--'))
    ax.text(xs[-1] + w + 2.05, y + h + 0.5, r'$T_{rel}(\alpha)$', ha='center', fontsize=10, color=INK)
    ax.text(xs[0] + (xs[-1] + w - xs[0]) / 2, 2.2, 'observed even when the object is hidden: pose comes from SMPL forward kinematics',
            ha='center', fontsize=9, color=MUTED)
    ax.text(ox + 4.5, 2.2, 'occluded: no direct image evidence', ha='center', fontsize=9, color=MUTED)
    ax.text(50, 0.3,
            r'$R_o(f)=R_w(f)\,R_{rel}(\alpha)$     $t_o(f)=t_w(f)+R_w(f)\,t_{rel}(\alpha)$     '
            r'$R_{rel}(\alpha)=\mathrm{slerp}(R^{pre}_{rel},R^{post}_{rel},\alpha)$     '
            r'$t_{rel}(\alpha)=(1-\alpha)\,t^{pre}_{rel}+\alpha\,t^{post}_{rel}$',
            ha='center', fontsize=10, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--seg', type=int, default=0, help='index into the occlusion segments')
    ap.add_argument('--n_inside', type=int, default=6)
    ap.add_argument('--context', type=int, default=90)
    ap.add_argument('--out_dir', default='experiments/track1_track2_reproduction/track1_filmstrip')
    args = ap.parse_args()
    seq = args.seq
    E = 'experiments/track1_track2_reproduction'

    views = json.load(open('splits/selected-views-map.json'))
    kid = int(views[seq].lstrip('k'))
    d = load_seq(seq, views)
    T = d['T']
    stored = joblib.load(f'{E}/track2_hand_attach/out/{seq}_all_handattach_v4.pkl')
    raw = stored['fp_poses_raw'][:, 0]
    t2 = stored['fp_poses'][:, 0]
    segments = [tuple(s) for s in stored['interp_segments']]
    print(seq, 'segments', segments, 'report', stored['hand_attach_report'])

    gt_R, gt_t, has_gt = d['gt_R'].copy(), d['gt_t'], d['has_gt']
    gt_R[~has_gt] = np.eye(3)
    e_raw, e_t2 = rot_err(raw[:, :3, :3], gt_R), rot_err(t2[:, :3, :3], gt_R)
    et_raw = np.linalg.norm(raw[:, :3, 3] - gt_t, axis=-1) * 100
    et_t2 = np.linalg.norm(t2[:, :3, 3] - gt_t, axis=-1) * 100
    seg_stats = []
    for (s, e) in segments:
        g = np.arange(s, e)[has_gt[s:e]]
        if len(g):
            seg_stats.append(dict(seg=[s, e], n_gt=len(g), raw_rot=float(e_raw[g].mean()), track2_rot=float(e_t2[g].mean()),
                                  raw_trans_cm=float(et_raw[g].mean()), track2_trans_cm=float(et_t2[g].mean())))
            print(seg_stats[-1])

    # real wrist trajectory + real anchor selection
    wR_raw, wt_raw = ha.compute_wrist_fk(seq, views)
    wR, wt = np.zeros_like(wR_raw), np.zeros_like(wt_raw)
    for wi in range(2):
        wR[:, wi], wt[:, wi] = ha.smooth_trajectory(wR_raw[:, wi], wt_raw[:, wi])
    verts = ha.load_mesh_verts_local(seq)
    s, e = segments[args.seg]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pr_R, pr_t, wi, dist = ha.propagate_segment(wR, wt, d['obj_R'], d['obj_t'], verts, d['vis'], (s, e), T,
                                                    ha.CONTACT_DIST_THRES, all_segments=[tuple(x) for x in segments])
    log = buf.getvalue()
    print(log)
    assert pr_R is not None, f'segment {(s, e)} had no anchors (spline fallback)'
    pr_R, pr_t = ha.blend_boundaries(pr_R, pr_t, raw[:, :3, :3], raw[:, :3, 3], s, e, T)
    diff_t = float(np.linalg.norm(pr_t - t2[s:e, :3, 3], axis=-1).max())
    print(f'recomputed vs stored Track2 in segment: max translation diff {diff_t * 100:.3f} cm')
    m = re.search(r'pre_anchors=\[(.*?)\] post_anchors=\[(.*?)\]', log)
    parse = lambda x: [int(v) for v in x.split(',') if v.strip()]
    pre, post = parse(m.group(1)), parse(m.group(2))

    inside = np.unique(np.linspace(s, e - 1, args.n_inside).astype(int))
    idx = ([pre[-1]] if pre else []) + inside.tolist() + ([post[0]] if post else [])
    labels = (['anchor (pre)'] if pre else []) + [f'{(f - s) / max(1, e - s - 1):.2f}' for f in inside] + (['anchor (post)'] if post else [])

    panels = read_panels(f'{E}/videos_with_gt/{seq}_raw_vs_track2_vs_gt_4col.mp4', idx)
    H, W = panels[idx[0]][0].shape[:2]
    K = np.array(get_intrinsics_unified('behave', seq, kid, wild_video=False), dtype=float).copy()
    K[:2] *= W / BEHAVE_W
    joints = joints_at(seq, kid, idx)

    masks = [overlay_mask(panels[i][c], panels[i][0]) for i in idx for c in (1, 2, 3)]
    for i in idx:  # keep the whole skeleton inside the crop
        uv = project(K, joints[i][:22]).astype(int)
        m0 = np.zeros((H, W), np.uint8)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
        m0[uv[:, 1], uv[:, 0]] = 1
        masks.append(m0)
    x, y, side = crop_box(masks, H, W, margin=0.08)
    crop = lambda a: np.ascontiguousarray(a[y:y + side, x:x + side].copy())

    def track2_panel(i):
        img = crop(panels[i][2])
        draw_tree_overlay(img, (x, y), K, joints[i], wi, wR[i, wi], wt[i, wi], t2[i, :3, 3])
        return img

    rows = [('Raw FP', lambda i: crop(panels[i][1])), ('Track2 + tree', track2_panel), ('GT', lambda i: crop(panels[i][3]))]
    n = len(idx)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED, 'text.color': INK,
                         'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'mathtext.fontset': 'dejavusans'})
    fig = plt.figure(figsize=(1.9 * n + 0.7, 1.9 * len(rows) + 6.0), dpi=170, facecolor='white')
    gs_top = fig.add_gridspec(1, 1, left=0.065, right=0.985, top=0.985, bottom=0.815)
    gs = fig.add_gridspec(len(rows), n, hspace=0.05, wspace=0.03, left=0.065, right=0.985, top=0.765, bottom=0.255)
    bottom = fig.add_gridspec(1, 3, wspace=0.17, left=0.065, right=0.985, top=0.195, bottom=0.055)
    schematic(fig.add_subplot(gs_top[0, 0]))
    for r, (name, fn) in enumerate(rows):
        for c, i in enumerate(idx):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(fn(i))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                head = labels[c] if labels[c].startswith('anchor') else rf'$\alpha$={labels[c]}'
                ax.set_title(f'{head}\nframe {i}', fontsize=9, color=MUTED, pad=3)
            if c == 0:
                ax.set_ylabel(name, fontsize=11, color=INK, labelpad=6)

    a, b = max(s - args.context, 0), min(e + args.context, T)
    xs = np.arange(a, b)
    gaps =lambda v: np.where(has_gt[a:b], v[a:b].astype(float), np.nan)
    charts = [('FP visibility', None), ('Rotation error to GT (deg)', (e_raw, e_t2)), ('Translation error to GT (cm)', (et_raw, et_t2))]
    for k, (title, arrs) in enumerate(charts):
        ax = fig.add_subplot(bottom[0, k])
        ax.axvspan(s, e - 1, color='#EDEDEA', zorder=0, lw=0)
        if arrs is None:
            ax.plot(xs, d['vis'][a:b], color=MUTED, lw=1.6)
            ax.axhline(0.5, color=MUTED, lw=0.8, ls=':')
            for frames, name in ((pre, 'pre anchors'), (post, 'post anchors')):
                if frames:
                    ax.scatter(frames, d['vis'][frames], s=28, color=TRACK2, zorder=3, edgecolor='white', linewidth=0.8)
                    ax.annotate(name, (np.mean(frames), d['vis'][frames].max()), xytext=(0, 6),
                                textcoords='offset points', ha='center', fontsize=8.5)
            ax.set_ylim(0, 1.15)
            ax.set_xlim(a, b)
        else:
            for arr, col, name, lw in zip(arrs, (RAW, TRACK2), ('Raw FP', 'Track2'), (1.6, 2)):
                ax.plot(xs, gaps(arr), color=col, lw=lw, solid_capstyle='round', label=name)
            ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=8.5, borderaxespad=0.1)
            ax.set_xlim(a, b)
            ax.set_ylim(bottom=0)
        ax.set_title(title, loc='left', fontsize=10, color=INK, pad=4)
        ax.grid(axis='y', color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, labelsize=8.5)
        ax.set_xlabel('Frame (shaded = occlusion segment)' if arrs is None
                      else 'Frame (shaded = occlusion; outside it Track2 equals raw)', fontsize=8.5)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f'{seq}_track2_seg{s}-{e}'
    png = osp.join(args.out_dir, f'{tag}.png')
    fig.savefig(png, facecolor='white')
    json.dump(dict(seq=seq, segment=[s, e], wrist='LR'[wi], pre_anchors=pre, post_anchors=post, frames=idx,
                   crop=[x, y, side], recomputed_vs_stored_max_cm=diff_t * 100, seg_stats=seg_stats),
              open(osp.join(args.out_dir, f'{tag}.json'), 'w'), indent=1)
    print(f'wrote {png}')


if __name__ == '__main__':
    main()
