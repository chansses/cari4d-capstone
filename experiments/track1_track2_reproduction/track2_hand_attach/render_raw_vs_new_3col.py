#!/usr/bin/env python3
"""
3-column raw-vs-corrected comparison video, each pose in its OWN panel
(unlike render_full_compare.py's combined mesh-only + combined-overlay
panels): (1) the original color video, unmodified; (2) the same video with
ONLY the raw FP mesh overlaid, red; (3) the same video with ONLY the
corrected (Track2/hand-attach) mesh overlaid, green. Lets the two poses be
compared side by side against the real frame without one silhouette
occluding/tinting the other.

Reuses the same real-data path as render_full_compare.py: real camera
intrinsics, the actual aligned Hunyuan3D mesh, the real source video via
behave_data.video_reader.VideoController, and Utils.nvdiffrast_render for
rasterizing the mesh at a given pose - no reimplementation of frame lookup,
intrinsics, or mesh rendering.

Usage:
  python experiments/track1_track2_reproduction/track2_hand_attach/render_raw_vs_new_3col.py \
      --seq Date03_Sub03_chairblack_lift \
      --interp_pkl experiments/track1_track2_reproduction/track2_hand_attach/out/Date03_Sub03_chairblack_lift_all_handattach_v4.pkl \
      --out_dir experiments/track1_track2_reproduction/track2_hand_attach/videos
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

RED = (255, 60, 60)    # raw FP, RGB (frames written directly as RGB, no BGR conversion)
GREEN = (60, 220, 60)  # corrected (Track2)


def render_mask(glctx, mesh_tensors, K, H, W, R, t):
    ob_in_cams = torch.eye(4, device='cuda', dtype=torch.float)[None]
    ob_in_cams[0, :3, :3] = torch.as_tensor(R, device='cuda', dtype=torch.float)
    ob_in_cams[0, :3, 3] = torch.as_tensor(t, device='cuda', dtype=torch.float)
    _, depth, _ = Utils.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=glctx,
                                           mesh_tensors=mesh_tensors, output_size=(H, W))
    return depth[0].cpu().numpy() > 0


def draw_mesh(img, mask, color, alpha=0.45, thickness=2):
    if not mask.any():
        return
    blended = alpha * np.array(color, dtype=np.float32) + (1 - alpha) * img[mask].astype(np.float32)
    img[mask] = np.clip(blended, 0, 255).astype(img.dtype)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--interp_pkl', required=True, help='pkl with fp_poses_raw (old/raw) and fp_poses (new/corrected)')
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--start_frame', type=int, default=0)
    ap.add_argument('--end_frame', type=int, default=None)
    ap.add_argument('--out_dir', default='experiments/track1_track2_reproduction/track2_hand_attach/videos')
    ap.add_argument('--out_name', default=None)
    ap.add_argument('--resize', type=float, default=0.5)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    data = joblib.load(args.interp_pkl)
    frames = data['frames']
    T = len(frames)
    raw_poses = data['fp_poses_raw'][:, 0]
    new_poses = data['fp_poses'][:, 0]
    end_frame = args.end_frame if args.end_frame is not None else T - 1

    views_map = json.load(open(args.views_map))
    kid = int(views_map[args.seq].lstrip('k'))

    mesh_matches = sorted(glob.glob(osp.join(args.mesh_root, f'{args.seq}_t*_k*_rgba')))
    assert mesh_matches, f'no mesh dir found under {args.mesh_root} for {args.seq}'
    mesh_dir = mesh_matches[0]
    mesh_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    mesh = trimesh.load(mesh_obj, process=False)
    mesh_tensors = Utils.make_mesh_tensors(mesh)
    glctx = dr.RasterizeCudaContext()
    print(f'{args.seq}: {T} frames, rendering [{args.start_frame},{end_frame}], mesh: {mesh_obj}')

    K = get_intrinsics_unified('behave', args.seq, kid, wild_video=False)
    controller = VideoController(osp.join(args.video_root, f'{args.seq}.{kid}.color.mp4'))

    os.makedirs(args.out_dir, exist_ok=True)
    out_name = args.out_name or f'{args.seq}_raw_vs_new_3col.mp4'
    out_path = osp.join(args.out_dir, out_name)
    writer = imageio.get_writer(out_path, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(args.start_frame, end_frame + 1):
        R_raw, t_raw = raw_poses[i, :3, :3], raw_poses[i, :3, 3]
        R_new, t_new = new_poses[i, :3, :3], new_poses[i, :3, 3]

        t_query = float(frames[i][1:]) if '/' not in frames[i] else float(frames[i].split('/')[-1][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        mask_raw = render_mask(glctx, mesh_tensors, K, H, W, R_raw, t_raw)
        mask_new = render_mask(glctx, mesh_tensors, K, H, W, R_new, t_new)

        panel_raw = img_orig.copy()
        panel_new = img_orig.copy()
        draw_mesh(panel_raw, mask_raw, RED)
        draw_mesh(panel_new, mask_new, GREEN)

        for panel, label in [(img_orig, '1) original'), (panel_raw, '2) raw FP (red)'), (panel_new, '3) corrected (green)')]:
            cv2.putText(panel, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, panel_raw, panel_new], axis=1)
        if args.resize != 1.0:
            composite = cv2.resize(composite, None, fx=args.resize, fy=args.resize, interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if (i - args.start_frame) % 200 == 0:
            print(f'{i}/{end_frame} rendered')

    writer.close()
    print(f'wrote {out_path}')


if __name__ == '__main__':
    main()
