#!/usr/bin/env python3
"""
Occlusion-segment comparison: true raw FP (never touched by anything) vs the
Transformer(v3) prediction, each in its OWN panel (not overlaid together),
same rendering approach as render_phase1_compare.py (real Hunyuan3D mesh +
nvdiffrast + VideoController) - just the opposite frame scope: mesh is only
drawn DURING occlusion segments (that's the only place raw and v3 actually
differ; outside segments they are identical by construction), instead of
excluding them.

Usage:
  python experiments/phase1_nonocc_smoothing/render_occlusion_raw_vs_v3.py \
      --seq Date03_Sub04_chairwood_lift \
      --pkl experiments/phase1_nonocc_smoothing/data/Date03_Sub04_chairwood_lift_all_v3_raw_compare.pkl \
      --out_dir experiments/phase1_nonocc_smoothing/verify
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
from scipy.spatial.transform import Rotation

import Utils
from behave_data.video_reader import VideoController
from behave_data.utils import get_intrinsics_unified


def render_masks(glctx, mesh_tensors, K, H, W, R_a, t_a, R_b, t_b):
    ob_in_cams = torch.eye(4, device='cuda', dtype=torch.float)[None].repeat(2, 1, 1)
    ob_in_cams[0, :3, :3] = torch.as_tensor(R_a, device='cuda', dtype=torch.float)
    ob_in_cams[0, :3, 3] = torch.as_tensor(t_a, device='cuda', dtype=torch.float)
    ob_in_cams[1, :3, :3] = torch.as_tensor(R_b, device='cuda', dtype=torch.float)
    ob_in_cams[1, :3, 3] = torch.as_tensor(t_b, device='cuda', dtype=torch.float)
    _, depth, _ = Utils.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=glctx,
                                           mesh_tensors=mesh_tensors, output_size=(H, W))
    depth = depth.cpu().numpy()
    return depth[0] > 0, depth[1] > 0


def draw_one_mask(img, mask, color, alpha=0.45):
    if not mask.any():
        return
    blended = (alpha * np.array(color, dtype=np.float32) + (1 - alpha) * img[mask].astype(np.float32))
    img[mask] = np.clip(blended, 0, 255).astype(img.dtype)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, 2, cv2.LINE_AA)


RED = (255, 60, 60)     # raw FP (never touched)
GREEN = (60, 220, 60)   # v3 (Transformer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--pkl', required=True, help="pkl with fp_poses_raw=true raw FP, fp_poses=v3 prediction")
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--out_dir', default='experiments/phase1_nonocc_smoothing/verify')
    ap.add_argument('--resize', type=float, default=0.5)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--pad', type=int, default=15, help='extra frames of context before/after each occlusion segment to include')
    ap.add_argument('--full', action='store_true', help='render every frame of the full sequence instead of just occlusion segments + padding')
    args = ap.parse_args()

    data = joblib.load(args.pkl)
    frames = data['frames']
    T = len(frames)
    raw_poses = data['fp_poses_raw'][:, 0]
    v3_poses = data['fp_poses'][:, 0]
    segments = data['interp_segments']
    if args.full:
        occ_mask = np.ones(T, dtype=bool)
        print(f'{args.seq}: {T} frames, {len(segments)} occlusion segment(s), '
              f'--full given: rendering all {T} frames')
    else:
        occ_mask = np.zeros(T, dtype=bool)
        for a, b in segments:
            occ_mask[max(0, a - args.pad):min(T, b + args.pad)] = True
        print(f'{args.seq}: {T} frames, {len(segments)} occlusion segment(s), '
              f'{int(occ_mask.sum())} frames rendered (segments + {args.pad}-frame padding), rest skipped')

    views_map = json.load(open(args.views_map))
    kid = int(views_map[args.seq].lstrip('k'))

    mesh_matches = sorted(glob.glob(osp.join(args.mesh_root, f'{args.seq}_t*_k*_rgba')))
    assert mesh_matches, f'no mesh dir found under {args.mesh_root} for {args.seq}'
    mesh_dir = mesh_matches[0]
    mesh_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    mesh = trimesh.load(mesh_obj, process=False)
    mesh_tensors = Utils.make_mesh_tensors(mesh)
    glctx = dr.RasterizeCudaContext()
    print(f'mesh: {mesh_obj} ({len(mesh.vertices)} verts)')

    K = get_intrinsics_unified('behave', args.seq, kid, wild_video=False)
    controller = VideoController(osp.join(args.video_root, f'{args.seq}.{kid}.color.mp4'))

    os.makedirs(args.out_dir, exist_ok=True)
    out_mp4 = osp.join(args.out_dir, f'{args.seq}_occlusion_raw_vs_v3.mp4')
    writer = imageio.get_writer(out_mp4, 'FFMPEG', fps=args.fps, macro_block_size=None)

    n_written = 0
    for i in range(T):
        if not occ_mask[i]:
            continue
        t_query = float(frames[i][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        img_raw = img_orig.copy()
        img_v3 = img_orig.copy()

        R_raw, t_raw = raw_poses[i, :3, :3], raw_poses[i, :3, 3]
        R_v3, t_v3 = v3_poses[i, :3, :3], v3_poses[i, :3, 3]
        mask_raw, mask_v3 = render_masks(glctx, mesh_tensors, K, H, W, R_raw, t_raw, R_v3, t_v3)
        draw_one_mask(img_raw, mask_raw, RED)
        draw_one_mask(img_v3, mask_v3, GREEN)

        in_seg = any(a <= i < b for a, b in segments)
        rel = R_raw.T @ R_v3
        d_R = float(Rotation.from_matrix(rel).magnitude() * 180 / np.pi)
        d_t = float(np.linalg.norm(t_raw - t_v3))
        tag = 'OCCLUDED (real gap)' if in_seg else 'context (padding)'
        header = f'{args.seq} frame {i}/{T} {frames[i]} [{tag}]  d_t={d_t:.3f}m  d_R={d_R:.1f}deg'
        for panel, label in [(img_orig, '1) original'), (img_raw, '2) raw FP - never touched (red)'), (img_v3, '3) Transformer v3 (green)')]:
            cv2.putText(panel, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img_orig, header, (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, img_raw, img_v3], axis=1)
        if args.resize != 1.0:
            new_w = int(round(composite.shape[1] * args.resize / 2) * 2)
            new_h = int(round(composite.shape[0] * args.resize / 2) * 2)
            composite = cv2.resize(composite, (new_w, new_h), interpolation=cv2.INTER_AREA)
        writer.append_data(composite)
        n_written += 1

    writer.close()
    print(f'wrote {n_written} frames to {out_mp4}')


if __name__ == '__main__':
    main()
