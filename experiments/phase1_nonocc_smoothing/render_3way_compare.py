#!/usr/bin/env python3
"""
FP-level (before CoCoNet) 3-way comparison: raw/prior pose vs the
Savitzky-Golay Phase1 result (v2, with outlier-rejection) vs the smoothing-
spline Phase1 result - each as its own single-color mesh overlay panel, same
rendering approach as render_phase1_compare.py (real Hunyuan3D mesh +
nvdiffrast + VideoController), just extended from 2 methods to 3.

Occluded frames are skipped (no mesh drawn) in all three panels - this
compares the non-occlusion smoothing methods only, consistent with how
render_phase1_compare.py already scopes this check.

Usage:
  python experiments/phase1_nonocc_smoothing/render_3way_compare.py \
      --seq Date03_Sub03_chairblack_lift \
      --savgol_pkl experiments/phase1_nonocc_smoothing/data/Date03_Sub03_chairblack_lift_all_phase1.pkl \
      --spline_pkl experiments/phase1_nonocc_smoothing/data/Date03_Sub03_chairblack_lift_all_phase1_spline.pkl \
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


def render_masks3(glctx, mesh_tensors, K, H, W, poses):
    """poses: list of (R,t) tuples, any length. Returns list of (H,W) bool masks, one per pose."""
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


RAW_COLOR = (255, 60, 60)      # raw/prior - red
SAVGOL_COLOR = (60, 220, 60)   # savgol v2 - green
SPLINE_COLOR = (60, 140, 255)  # smoothing spline - orange/blue-ish (BGR-ish tuple, cv2 uses RGB here consistently with rest of file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--savgol_pkl', required=True)
    ap.add_argument('--spline_pkl', required=True)
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--out_dir', default='experiments/phase1_nonocc_smoothing/verify')
    ap.add_argument('--resize', type=float, default=0.45)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    savgol_data = joblib.load(args.savgol_pkl)
    spline_data = joblib.load(args.spline_pkl)
    frames = savgol_data['frames']
    T = len(frames)
    raw_poses = savgol_data['fp_poses_prior'][:, 0]   # (T,4,4) - same for both (both start from same occ-interp input)
    savgol_poses = savgol_data['fp_poses'][:, 0]
    spline_poses = spline_data['fp_poses'][:, 0]
    segments = savgol_data['phase1_nonocc_runs']
    occ_mask = np.ones(T, dtype=bool)
    for a, b in segments:
        occ_mask[a:b] = False  # runs are non-occluded; invert to get occluded mask
    print(f'{args.seq}: {T} frames, {int(occ_mask.sum())} occluded (excluded from this check)')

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
    out_mp4 = osp.join(args.out_dir, f'{args.seq}_3way_fplevel_compare.mp4')
    writer = imageio.get_writer(out_mp4, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(T):
        t_query = float(frames[i][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        img_raw = img_orig.copy()
        img_savgol = img_orig.copy()
        img_spline = img_orig.copy()

        if not occ_mask[i]:
            R_raw, t_raw = raw_poses[i, :3, :3], raw_poses[i, :3, 3]
            R_sg, t_sg = savgol_poses[i, :3, :3], savgol_poses[i, :3, 3]
            R_sp, t_sp = spline_poses[i, :3, :3], spline_poses[i, :3, 3]
            masks = render_masks3(glctx, mesh_tensors, K, H, W, [(R_raw, t_raw), (R_sg, t_sg), (R_sp, t_sp)])
            draw_one_mask(img_raw, masks[0], RAW_COLOR)
            draw_one_mask(img_savgol, masks[1], SAVGOL_COLOR)
            draw_one_mask(img_spline, masks[2], SPLINE_COLOR)

        tag = 'OCCLUDED - excluded' if occ_mask[i] else 'non-occluded'
        header = f'{args.seq} frame {i}/{T} {frames[i]} [{tag}]'
        for panel, label in [(img_orig, '1) original'), (img_raw, '2) raw/prior (red)'),
                              (img_savgol, '3) savgol v2 (green)'), (img_spline, '4) smoothing spline (orange)')]:
            cv2.putText(panel, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img_orig, header, (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, img_raw, img_savgol, img_spline], axis=1)
        if args.resize != 1.0:
            new_w = int(round(composite.shape[1] * args.resize / 2) * 2)
            new_h = int(round(composite.shape[0] * args.resize / 2) * 2)
            composite = cv2.resize(composite, (new_w, new_h), interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if i % 200 == 0:
            print(f'{i}/{T} frames rendered')

    writer.close()
    print(f'wrote {out_mp4}')


if __name__ == '__main__':
    main()
