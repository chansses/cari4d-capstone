#!/usr/bin/env python3
"""
FP-level N-way comparison for Track 1 (non-occlusion) smoothing variants:
each named pkl's fp_poses gets its own color-coded panel, real Hunyuan3D mesh
+ nvdiffrast rendering, same approach as the other render_*compare.py scripts
in this repo. Occluded frames are skipped (Track 1 doesn't touch them).

Usage:
  python render_nway_compare.py --seq <seq> \
    --pkl raw=<pkl with fp_poses_prior as the raw source> \
    --pkl w7p2=<phase1.pkl (uses its own fp_poses)> \
    --pkl w5p2=<phase1_window5.pkl> \
    --pkl w5p3=<phase1_window5poly3.pkl> \
    --out_dir <dir>
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

sys.path.append(os.getcwd())

import cv2
import imageio
import joblib
import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr

import Utils
from behave_data.video_reader import VideoController
from behave_data.utils import get_intrinsics_unified

COLORS = [(255, 60, 60), (60, 220, 60), (60, 140, 255), (220, 60, 220), (255, 200, 40)]


def render_masks_n(glctx, mesh_tensors, K, H, W, poses):
    n = len(poses)
    ob_in_cams = torch.eye(4, device='cuda', dtype=torch.float)[None].repeat(n, 1, 1)
    for i, (R, t) in enumerate(poses):
        ob_in_cams[i, :3, :3] = torch.as_tensor(R, device='cuda', dtype=torch.float)
        ob_in_cams[i, :3, 3] = torch.as_tensor(t, device='cuda', dtype=torch.float)
    _, depth, _ = Utils.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=glctx,
                                           mesh_tensors=mesh_tensors, output_size=(H, W))
    depth = depth.cpu().numpy()
    return [depth[i] > 0 for i in range(n)]


def draw_one_mask(img, mask, color, alpha=0.45):
    if not mask.any():
        return
    blended = (alpha * np.array(color, dtype=np.float32) + (1 - alpha) * img[mask].astype(np.float32))
    img[mask] = np.clip(blended, 0, 255).astype(img.dtype)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--pkl', action='append', required=True, help='name=path, first one must have fp_poses_prior (raw)')
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--resize', type=float, default=0.4)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    methods = []
    ref_data = None
    for spec in args.pkl:
        name, path = spec.split('=', 1)
        d = joblib.load(path)
        if ref_data is None:
            ref_data = d
        methods.append((name, d['fp_poses'][:, 0]))

    frames = ref_data['frames']
    T = len(frames)
    runs = ref_data['phase1_nonocc_runs']
    occ_mask = np.ones(T, dtype=bool)
    for a, b in runs:
        occ_mask[a:b] = False
    print(f'{args.seq}: {T} frames, {int(occ_mask.sum())} occluded (excluded)')

    views_map = json.load(open(args.views_map))
    kid = int(views_map[args.seq].lstrip('k'))

    mesh_matches = sorted(glob.glob(osp.join(args.mesh_root, f'{args.seq}_t*_k*_rgba')))
    mesh_dir = mesh_matches[0]
    mesh_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    mesh = trimesh.load(mesh_obj, process=False)
    mesh_tensors = Utils.make_mesh_tensors(mesh)
    glctx = dr.RasterizeCudaContext()
    print(f'mesh: {mesh_obj} ({len(mesh.vertices)} verts)')

    K = get_intrinsics_unified('behave', args.seq, kid, wild_video=False)
    controller = VideoController(osp.join(args.video_root, f'{args.seq}.{kid}.color.mp4'))

    os.makedirs(args.out_dir, exist_ok=True)
    names_tag = '_'.join(n for n, _ in methods)
    out_mp4 = osp.join(args.out_dir, f'{args.seq}_nway_{names_tag}.mp4')
    writer = imageio.get_writer(out_mp4, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(T):
        t_query = float(frames[i][1:]) if frames[i].startswith('/') else float(frames[i].split('/')[-1].lstrip('t'))
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        panels = [img_orig]
        if not occ_mask[i]:
            poses = [(m[1][i, :3, :3], m[1][i, :3, 3]) for m in methods]
            masks = render_masks_n(glctx, mesh_tensors, K, H, W, poses)
            for (name, _), mask, c in zip(methods, masks, COLORS):
                p = img_orig.copy()
                draw_one_mask(p, mask, c)
                panels.append(p)
        else:
            panels += [img_orig.copy() for _ in methods]

        header = f'{args.seq} frame {i}/{T} {frames[i]}' + (' [OCCLUDED]' if occ_mask[i] else '')
        for panel, label in zip(panels, ['1) original'] + [f'{j+2}) {n}' for j, (n, _) in enumerate(methods)]):
            cv2.putText(panel, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(panels[0], header, (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate(panels, axis=1)
        if args.resize != 1.0:
            new_w = int(round(composite.shape[1] * args.resize / 2) * 2)
            new_h = int(round(composite.shape[0] * args.resize / 2) * 2)
            composite = cv2.resize(composite, (new_w, new_h), interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if i % 200 == 0:
            print(f'{i}/{T}')

    writer.close()
    print(f'wrote {out_mp4}')


if __name__ == '__main__':
    main()
