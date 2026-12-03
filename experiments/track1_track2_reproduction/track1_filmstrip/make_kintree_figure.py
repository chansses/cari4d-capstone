#!/usr/bin/env python3
"""
Kinematic-tree explanation figure on real data: how a wrist pose comes from the
SMPL tree and how the object's wrist-relative transform is obtained and reused.

Two checks are printed and stored in the json so the drawn explanation cannot
disagree with the code:
1. Hand-written FK (parent-to-child products of the local rotations) vs smpl().
2. Wrist * T_rel at the occluded frame vs the stored Track2 pose.

The body render is a simple CPU painter's-algorithm drawing for illustration
only; it is not used for any measurement.
"""
import argparse
import contextlib
import glob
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
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

import hand_attach_v4 as ha
from _common import load_seq
from lib_smpl import get_smpl
from make_filmstrip import INK, MUTED, GT

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CHAINS = {0: [0, 3, 6, 9, 13, 16, 18, 20], 1: [0, 3, 6, 9, 14, 17, 19, 21]}
NAMES = ['Pelvis', 'Spine1', 'Spine2', 'Spine3', 'Collar', 'Shoulder', 'Elbow', 'Wrist']
CHAIN_COL, OBJ_COL = (201, 138, 0), (15, 107, 79)
BODY_COL, BG = (205, 208, 214), (255, 255, 255)
S = 1100  # panel pixels


def fit(pts_list, margin=0.07):
    p = np.concatenate(pts_list)[:, :2]
    lo, hi = p.min(0), p.max(0)
    scale = S * (1 - 2 * margin) / (hi - lo).max()
    return lambda q: (q[..., :2] - (lo + hi) / 2) * scale + S / 2


def paint(img, to2d, parts):
    """parts: [(verts_view, faces, rgb)]. Smaller z = nearer the viewer."""
    tris, cols = [], []
    for v, f, c in parts:
        a, b, c3 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        n = np.cross(b - a, c3 - a)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        shade = 0.62 + 0.38 * np.abs(n @ np.array([0.25, -0.35, -0.9]) / 1.0)
        tris.append(v[f])
        cols.append(np.outer(np.clip(shade, 0, 1.0), c))
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    uv = to2d(tris)
    for k in np.argsort(-tris[:, :, 2].mean(1)):
        cv2.fillConvexPoly(img, np.round(uv[k] * 16).astype(np.int32), tuple(float(x) for x in cols[k]),
                           cv2.LINE_AA, 4)


def line(img, to2d, a, b, col, w):
    p = np.round(to2d(np.stack([a, b])) * 8).astype(int)
    cv2.line(img, tuple(p[0]), tuple(p[1]), col, w, cv2.LINE_AA, 3)


def dot(img, to2d, a, col, r):
    p = np.round(to2d(a[None])[0] * 8).astype(int)
    cv2.circle(img, tuple(p), r << 3, col, -1, cv2.LINE_AA, 3)


def skeleton(img, to2d, J, chain):
    for j, p in enumerate(PARENTS):
        if p >= 0:
            line(img, to2d, J[j], J[p], (130, 130, 130), 3)
    for a, b in zip(chain[:-1], chain[1:]):
        line(img, to2d, J[a], J[b], CHAIN_COL, 8)
    for j in chain:
        dot(img, to2d, J[j], CHAIN_COL, 10)


def axes3(img, to2d, o, R, length):
    for c, col in enumerate([(214, 39, 40), (44, 160, 44), (31, 119, 180)]):
        line(img, to2d, o, o + R[:, c] * length, col, 6)


def dashed(img, to2d, a, b, col, w, n=12):
    for i in range(0, n, 2):
        line(img, to2d, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, col, w)


def view_rot(yaw, pitch):
    return Rotation.from_euler('xy', [pitch, yaw], degrees=True).as_matrix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--seg', type=int, default=0)
    ap.add_argument('--anchor', type=int, default=188)
    ap.add_argument('--occ', type=int, default=273)
    ap.add_argument('--yaw', type=float, default=-55, help='viewer rotation around the camera y axis')
    ap.add_argument('--pitch', type=float, default=-8)
    ap.add_argument('--out_dir', default='experiments/track1_track2_reproduction/track1_filmstrip')
    args = ap.parse_args()
    seq, a, f = args.seq, args.anchor, args.occ
    E = 'experiments/track1_track2_reproduction'

    views = json.load(open('splits/selected-views-map.json'))
    kid = int(views[seq].lstrip('k'))
    d = load_seq(seq, views)
    T = d['T']
    stored = joblib.load(f'{E}/track2_hand_attach/out/{seq}_all_handattach_v4.pkl')
    t2 = stored['fp_poses'][:, 0]
    s, e = [tuple(x) for x in stored['interp_segments']][args.seg]

    # same anchors / wrist choice as the real Track2 run
    wR_raw, wt_raw = ha.compute_wrist_fk(seq, views)
    wR, wt = np.zeros_like(wR_raw), np.zeros_like(wt_raw)
    for w in range(2):
        wR[:, w], wt[:, w] = ha.smooth_trajectory(wR_raw[:, w], wt_raw[:, w])
    buf = io.StringIO()
    segs = [tuple(x) for x in stored['interp_segments']]
    with contextlib.redirect_stdout(buf):
        _, _, wi, _ = ha.propagate_segment(wR, wt, d['obj_R'], d['obj_t'], ha.load_mesh_verts_local(seq), d['vis'],
                                           (s, e), T, ha.CONTACT_DIST_THRES, all_segments=segs)
    m = re.search(r'pre_anchors=\[(.*?)\] post_anchors=\[(.*?)\]', buf.getvalue())
    pre, post = [[int(v) for v in g.split(',') if v.strip()] for g in m.groups()]
    assert a in pre, f'--anchor {a} is not one of the real pre anchors {pre}'
    assert s <= f < e and 6 <= f - s < e - s - 6, 'pick an occluded frame outside the 6-frame boundary blend'
    chain = CHAINS[wi]

    relR_pre, relt_pre = ha.rel_from_anchors(wR, wt, d['obj_R'], d['obj_t'], pre, wi)
    relR_post, relt_post = ha.rel_from_anchors(wR, wt, d['obj_R'], d['obj_t'], post, wi)
    alpha = (f - s) / (e - s - 1)
    relR = ha.slerp(relR_pre, relR_post, alpha)
    relt = (1 - alpha) * relt_pre + alpha * relt_post
    pred_R = ha.rotmat_align(wR[f, wi] @ relR)
    pred_t = wt[f, wi] + wR[f, wi] @ relt
    chk_t = float(np.linalg.norm(pred_t - t2[f, :3, 3]) * 100)
    chk_r = float(Rotation.from_matrix(pred_R.T @ t2[f, :3, :3]).magnitude() * 180 / np.pi)

    # single-anchor transform for the anchor panel
    rel_a_R = wR[a, wi].T @ d['obj_R'][a]
    rel_a_t = wR[a, wi].T @ (d['obj_t'][a] - wt[a, wi])
    print(f'wrist={wi}, alpha={alpha:.3f}, |t_rel| anchor={np.linalg.norm(rel_a_t)*100:.1f}cm, '
          f'pred vs stored: {chk_t:.4f}cm {chk_r:.4f}deg')

    # SMPL
    nlf = joblib.load(f'data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl')
    k = nlf['kids'].index(kid)
    smpl = get_smpl(nlf['gender'], hands=True, num_betas=nlf['betas'].shape[-1])
    faces = smpl.faces if hasattr(smpl, 'faces') else smpl.smpl_model.faces
    faces = faces.cpu().numpy() if torch.is_tensor(faces) else np.asarray(faces)
    faces = faces.astype(np.int64)

    def run(i):
        with torch.no_grad():
            o = smpl(torch.from_numpy(nlf['poses'][[i], k].astype(np.float32)),
                     betas=torch.from_numpy(nlf['betas'][[i], k].astype(np.float32)),
                     transl=torch.from_numpy(nlf['transls'][[i], k].astype(np.float32)), ret_glb_rot=True)
        return o[0][0].numpy(), o[1][0].numpy(), o[4][0].numpy()

    with torch.no_grad():
        rest = smpl(torch.zeros(1, nlf['poses'].shape[-1]),
                    betas=torch.from_numpy(nlf['betas'][[a], k].astype(np.float32)),
                    transl=torch.zeros(1, 3), ret_glb_rot=True)
    rest_v, rest_J = rest[0][0].numpy(), rest[1][0].numpy()

    def manual_fk(i):
        local = Rotation.from_rotvec(nlf['poses'][i, k].reshape(-1, 3)[:22]).as_matrix()
        with torch.no_grad():  # NLF betas differ per frame, so the rest joints do too
            Jr = smpl(torch.zeros(1, nlf['poses'].shape[-1]),
                      betas=torch.from_numpy(nlf['betas'][[i], k].astype(np.float32)),
                      transl=torch.zeros(1, 3), ret_glb_rot=True)[1][0].numpy()
        G_R, G_t = {0: local[0]}, {0: Jr[0] + nlf['transls'][i, k]}
        for j in range(1, 22):
            p = PARENTS[j]
            G_R[j] = G_R[p] @ local[j]
            G_t[j] = G_t[p] + G_R[p] @ (Jr[j] - Jr[p])
        return local, G_R, G_t

    report = {}
    for name, i in (('anchor', a), ('occluded', f)):
        _, J, glb = run(i)
        _, G_R, G_t = manual_fk(i)
        w = chain[-1]
        report[name] = dict(frame=i, fk_wrist_pos_err_cm=float(np.linalg.norm(G_t[w] - J[w]) * 100),
                            fk_wrist_rot_err_deg=float(Rotation.from_matrix(G_R[w].T @ glb[w]).magnitude() * 180 / np.pi))
        print(name, report[name])

    mesh_dir = sorted(glob.glob(f'data/behave-recon-meshes/behave-seqs/{seq}_t*_k*_rgba'))[0]
    mesh = trimesh.load(f'{mesh_dir}/{osp.basename(mesh_dir)}_align.obj', process=False)
    ov, of = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64)
    if len(of) > 40000:
        of = of[:: len(of) // 40000]
    print('object faces', len(of))

    V = view_rot(args.yaw, args.pitch)

    # panel A: rest pose (SMPL y is up; image y is down)
    Rest = np.diag([1.0, -1.0, -1.0])
    rv, rJ = rest_v @ Rest.T, rest_J[:22] @ Rest.T
    to2d = fit([rv])
    A = np.full((S, S, 3), 255, np.uint8)
    paint(A, to2d, [(rv, faces, BODY_COL)])
    skeleton(A, to2d, rJ, chain)

    # panel B / C: posed, seen from an outside viewpoint
    def posed(i, R_o, t_o):
        v, J, _ = run(i)
        c = J[0]
        vv = (v - c) @ V.T
        JJ = (J[:22] - c) @ V.T
        oo = ((ov @ R_o.T + t_o) - c) @ V.T
        return vv, JJ, oo, c

    panels = []
    for i, R_o, t_o in ((a, d['obj_R'][a], d['obj_t'][a]), (f, pred_R, pred_t)):
        vv, JJ, oo, c = posed(i, R_o, t_o)
        to = fit([vv, oo])
        img = np.full((S, S, 3), 255, np.uint8)
        paint(img, to, [(vv, faces, BODY_COL), (oo, of, OBJ_COL)])
        skeleton(img, to, JJ, chain)
        w_v = (wt[i, wi] - c) @ V.T
        o_v = (t_o - c) @ V.T
        Rw_v = V @ wR[i, wi]
        Ro_v = V @ R_o
        if i == f:
            g = ((ov[::25] @ d['gt_R'][f].T + d['gt_t'][f]) - c) @ V.T
            for q in to(g).astype(int):
                if 0 <= q[0] < S and 0 <= q[1] < S:
                    cv2.circle(img, tuple(q), 2, (47, 111, 222), -1, cv2.LINE_AA)
        dashed(img, to, w_v, o_v, (20, 20, 20), 5)
        axes3(img, to, w_v, Rw_v, 0.13)
        axes3(img, to, o_v, Ro_v, 0.20)
        dot(img, to, o_v, (20, 20, 20), 11)
        dot(img, to, w_v, (20, 20, 20), 11)
        panels.append(img)

    local_a = manual_fk(a)[0]
    local_f = manual_fk(f)[0]
    ang = lambda L, j: Rotation.from_matrix(L[j]).magnitude() * 180 / np.pi

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'mathtext.fontset': 'dejavusans'})
    fig = plt.figure(figsize=(16, 8.6), dpi=170, facecolor='white')
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.36], wspace=0.04, hspace=0.12, left=0.02, right=0.98, top=0.95, bottom=0.04)
    titles = ['A. Tree: each joint is defined relative to its parent',
              f'B. Anchor, frame {a}: object visible, measure ' + r'$T_{rel}$',
              f'C. Occluded, frame {f}: reuse it, ' + rf'$\alpha$={alpha:.2f}']
    for c, (img, t) in enumerate(zip([A] + panels, titles)):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(t, loc='left', fontsize=12.5, color=INK, pad=6)
    # chain labels on the rest pose
    ax = fig.axes[0]
    uv = to2d(rJ)
    side = 1 if wi == 1 else -1
    offsets = {'Pelvis': (14, -4), 'Spine1': (14, -4), 'Spine2': (14, -8), 'Spine3': (14, 2),
               'Collar': (20, 22), 'Shoulder': (-14, 30), 'Elbow': (-12, 26), 'Wrist': (-10, 26)}
    for name, j in zip(NAMES, chain):
        ax.annotate(name, uv[j], xytext=offsets[name], textcoords='offset points', fontsize=9.5, color=INK,
                    fontweight='bold', bbox=dict(fc='white', ec='none', alpha=0.8, pad=1),
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    fig.axes[1].text(0.02, -0.02, 'Green: FP object   Dashed: wrist-object link   RGB: local axes',
                     transform=fig.axes[1].transAxes, fontsize=9.5, color=MUTED, va='top')
    fig.axes[2].text(0.02, -0.02, 'Green: predicted object   Blue dots: GT object   Dashed: blended ' + r'$T_{rel}(\alpha)$',
                     transform=fig.axes[2].transAxes, fontsize=9.5, color=MUTED, va='top')

    ax = fig.add_subplot(gs[1, :2])
    ax.axis('off')
    txt = [
        ('1. Local', r'$L_j$ = rotation $R(\theta_j)$ + bone offset $(J_j-J_{parent(j)})$, both relative to the parent'),
        ('2. FK', r'$G_{wrist}=G_{root}\,L_{3}\,L_{6}\,L_{9}\,L_{%d}\,L_{%d}\,L_{%d}\,L_{%d}$' % tuple(chain[-4:])),
        ('3. Measure', r'At a visible anchor: $R_{rel}=R_w^{\top}R_o$,   $t_{rel}=R_w^{\top}(t_o-t_w)$   i.e. $T_{rel}=G_{wrist}^{-1}\,T_o$'),
        ('4. Reuse', r'While occluded: $T_o(f)=G_{wrist}(f)\,T_{rel}(\alpha)$'),
    ]
    for r, (h, b) in enumerate(txt):
        y = 0.86 - r * 0.25
        ax.text(0.0, y, h, fontsize=11.5, fontweight='bold', va='center', transform=ax.transAxes)
        ax.text(0.11, y, b, fontsize=12.5, va='center', transform=ax.transAxes)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    head = f'{"Joint":<10}{"Bone cm":>8}{"f"+str(a)+" deg":>10}{"f"+str(f)+" deg":>10}'
    rows = [head, '-' * len(head)]
    for name, j in zip(NAMES, chain):
        bone = 0.0 if j == 0 else np.linalg.norm(rest_J[j] - rest_J[PARENTS[j]]) * 100
        rows.append(f'{name:<10}{bone:>8.1f}{ang(local_a, j):>10.1f}{ang(local_f, j):>10.1f}')
    ax.text(0.0, 1.0, '\n'.join(rows), family='DejaVu Sans Mono', fontsize=10, va='top', transform=ax.transAxes)
    ax.text(0.0, 0.0, 'deg = local rotation relative to the parent (Pelvis: global, in camera frame)',
            fontsize=9, color=MUTED, va='top', transform=ax.transAxes)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f'{seq}_kintree_a{a}_f{f}'
    png = osp.join(args.out_dir, f'{tag}.png')
    fig.savefig(png, facecolor='white')
    json.dump(dict(seq=seq, wrist='LR'[wi], alpha=alpha, pre_anchors=pre, post_anchors=post,
                   t_rel_anchor_cm=float(np.linalg.norm(rel_a_t) * 100),
                   pred_vs_stored_cm=chk_t, pred_vs_stored_deg=chk_r, fk_check=report,
                   pre_post_disagree_deg=float(Rotation.from_matrix(relR_pre.T @ relR_post).magnitude() * 180 / np.pi)),
              open(osp.join(args.out_dir, f'{tag}.json'), 'w'), indent=1)
    print(f'wrote {png}')


if __name__ == '__main__':
    main()
