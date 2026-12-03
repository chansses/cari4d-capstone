#!/usr/bin/env python3
"""
Same rendering approach as render_full_compare.py, but comparing Phase 1's
input ('fp_poses_prior' - raw outside occlusion segments, spline-interp
inside them, i.e. everything produced before smooth_nonocclusion.py ran)
against its output ('fp_poses' - same occlusion handling, PLUS
Savitzky-Golay smoothing on the non-occluded frames). This isolates exactly
what Phase 1 changed, instead of re-showing the raw-vs-occlusion-interp
comparison render_full_compare.py already covers.

Renders every frame of the full sequence - occluded AND non-occluded alike
- so both regimes are visible in one video, as requested. Reuses the same
real mesh + nvdiffrast rasterizer + VideoController/get_intrinsics_unified
utilities as render_full_compare.py (and the real pipeline), not a
reimplementation.

This module lives under experiments/phase1_nonocc_smoothing/, separate from
experiments/fp_occlusion_interp/ - reads that folder's real mesh/video
assets but writes its own outputs only under this folder.

Usage:
  python experiments/phase1_nonocc_smoothing/render_phase1_compare.py \
      --seq Date03_Sub03_chairblack_lift \
      --phase1_pkl experiments/phase1_nonocc_smoothing/data/Date03_Sub03_chairblack_lift_all_phase1.pkl \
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


def render_masks(glctx, mesh_tensors, K, H, W, R_raw, t_raw, R_new, t_new):
    ob_in_cams = torch.eye(4, device='cuda', dtype=torch.float)[None].repeat(2, 1, 1)
    ob_in_cams[0, :3, :3] = torch.as_tensor(R_raw, device='cuda', dtype=torch.float)
    ob_in_cams[0, :3, 3] = torch.as_tensor(t_raw, device='cuda', dtype=torch.float)
    ob_in_cams[1, :3, :3] = torch.as_tensor(R_new, device='cuda', dtype=torch.float)
    ob_in_cams[1, :3, 3] = torch.as_tensor(t_new, device='cuda', dtype=torch.float)
    _, depth, _ = Utils.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=glctx,
                                           mesh_tensors=mesh_tensors, output_size=(H, W))
    depth = depth.cpu().numpy()
    return depth[0] > 0, depth[1] > 0


def draw_mask_fill(img, mask, color, alpha=0.45):
    if not mask.any():
        return
    blended = (alpha * np.array(color, dtype=np.float32) + (1 - alpha) * img[mask].astype(np.float32))
    img[mask] = np.clip(blended, 0, 255).astype(img.dtype)


def draw_mask_outline(img, mask, color, thickness=2):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)


RED = (255, 60, 60)    # prior (before Phase 1)
GREEN = (60, 220, 60)  # after Phase 1 smoothing


def draw_one_mask(img, mask, color):
    draw_mask_fill(img, mask, color)
    draw_mask_outline(img, mask, color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--phase1_pkl', default=None, help='defaults to experiments/phase1_nonocc_smoothing/data/{seq}_all_phase1.pkl')
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--out_dir', default='experiments/phase1_nonocc_smoothing/verify')
    ap.add_argument('--resize', type=float, default=0.5)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    phase1_pkl = args.phase1_pkl or f'experiments/phase1_nonocc_smoothing/data/{args.seq}_all_phase1.pkl'
    data = joblib.load(phase1_pkl)
    frames = data['frames']
    T = len(frames)
    prior_poses = data['fp_poses_prior'][:, 0]  # (T,4,4) - before Phase 1 (raw + occlusion-interp)
    new_poses = data['fp_poses'][:, 0]          # (T,4,4) - after Phase 1 (+ non-occlusion smoothing)
    segments = data['interp_segments']
    occ_mask = np.zeros(T, dtype=bool)
    for s, e in segments:
        occ_mask[s:e] = True
    print(f'{args.seq}: {T} frames, {len(segments)} occlusion segment(s) covering {int(occ_mask.sum())} frames '
          f'(Phase 1 smoothing scope: {T - int(occ_mask.sum())} non-occluded frames)')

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
    out_mp4 = osp.join(args.out_dir, f'{args.seq}_phase1_compare.mp4')
    writer = imageio.get_writer(out_mp4, 'FFMPEG', fps=args.fps, macro_block_size=None)

    transl_diff = np.zeros(T)
    rot_diff_deg = np.zeros(T)

    for i in range(T):
        R_prior, t_prior = prior_poses[i, :3, :3], prior_poses[i, :3, 3]
        R_new, t_new = new_poses[i, :3, :3], new_poses[i, :3, 3]
        transl_diff[i] = float(np.linalg.norm(t_prior - t_new))
        rel = R_prior.T @ R_new
        rot_diff_deg[i] = float(Rotation.from_matrix(rel).magnitude() * 180 / np.pi)

        t_query = float(frames[i][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        img_prior = img_orig.copy()
        img_new = img_orig.copy()

        if occ_mask[i]:
            # occluded frame: this check is scoped to Phase 1 (non-occlusion
            # smoothing) only - the occlusion-segment interpolation from
            # interpolate_object_pose.py is a separate, already-reviewed
            # piece of work, so deliberately don't render a mesh for it here
            # (prior_poses == new_poses at these frames anyway, since Phase 1
            # never touches them - drawing both would just be a misleading
            # no-op "comparison").
            pass
        else:
            mask_prior, mask_new = render_masks(glctx, mesh_tensors, K, H, W, R_prior, t_prior, R_new, t_new)
            draw_one_mask(img_prior, mask_prior, RED)
            draw_one_mask(img_new, mask_new, GREEN)

        tag = 'OCCLUDED - excluded from Phase1 check' if occ_mask[i] else 'non-occluded - Phase1 smoothing shown'
        header = (f'{args.seq} frame {i}/{T} {frames[i]} [{tag}]  '
                  f'd_t={transl_diff[i]:.4f}m  d_R={rot_diff_deg[i]:.2f}deg')
        for panel, label in [(img_orig, '1) original'), (img_prior, '2) prior / no smoothing (red)'), (img_new, '3) Phase1 smoothed (green)')]:
            cv2.putText(panel, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img_orig, header, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, img_prior, img_new], axis=1)
        if args.resize != 1.0:
            composite = cv2.resize(composite, None, fx=args.resize, fy=args.resize, interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if i % 200 == 0:
            print(f'{i}/{T} frames rendered')

    writer.close()
    print(f'wrote {out_mp4}')

    diff_out = osp.join(args.out_dir, f'{args.seq}_phase1_framediff.json')
    json.dump({
        'seq': args.seq,
        'num_frames': T,
        'occluded_frame_idx': np.where(occ_mask)[0].tolist(),
        'transl_diff_m': transl_diff.tolist(),
        'rot_diff_deg': rot_diff_deg.tolist(),
    }, open(diff_out, 'w'))
    print(f'wrote per-frame diff to {diff_out}')

    non_occ = ~occ_mask
    print(f'non-occluded frames: mean d_t={transl_diff[non_occ].mean():.4f}m max={transl_diff[non_occ].max():.4f}m, '
          f'mean d_R={rot_diff_deg[non_occ].mean():.2f}deg max={rot_diff_deg[non_occ].max():.2f}deg')
    print(f'occluded frames (should be exactly 0, Phase1 does not touch them): '
          f'max d_t={transl_diff[occ_mask].max() if occ_mask.any() else 0:.6f}m')


if __name__ == '__main__':
    main()
