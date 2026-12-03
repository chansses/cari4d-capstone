#!/usr/bin/env python3
"""
3-column occlusion-segment verification video: (1) the original color video,
unmodified; (2) the original video with the object mesh overlaid ONLY on
frames classified as NON-occluded (occlusion frames show the bare original
frame, no mesh); (3) the original video with the mesh overlaid ONLY on
frames classified as OCCLUDED (non-occlusion frames show the bare original
frame, no mesh). Watching panels 2 and 3 side by side, the mesh should
visibly "blink out" of panel 2 and "blink in" on panel 3 exactly at the
occlusion-segment boundary - a direct visual check that the occlusion
detector's segments line up with what's actually happening in the video.

Reuses the same real-data path as render_full_compare.py: the occlusion-only
interpolated pose + interp_segments from the interp pkl, the actual aligned
Hunyuan3D mesh, real camera intrinsics, and the real source video via
behave_data.video_reader.VideoController / Utils.nvdiffrast_render - not a
reimplementation of frame lookup, intrinsics, or mesh rendering.

Usage:
  python experiments/track1_track2_reproduction/render_occ_split_overlay.py \
      --seq Date03_Sub03_chairblack_lift \
      --start_frame 180 --end_frame 450 \
      --out experiments/track1_track2_reproduction/Date03_Sub03_chairblack_lift_occ_split_overlay.mp4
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


GREEN = (60, 220, 60)  # RGB (img_orig/composite are RGB, written directly via imageio)
RED = (220, 60, 60)


def render_mask(glctx, mesh_tensors, K, H, W, R, t):
    ob_in_cams = torch.eye(4, device='cuda', dtype=torch.float)[None]
    ob_in_cams[0, :3, :3] = torch.as_tensor(R, device='cuda', dtype=torch.float)
    ob_in_cams[0, :3, 3] = torch.as_tensor(t, device='cuda', dtype=torch.float)
    _, depth, _ = Utils.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=glctx,
                                           mesh_tensors=mesh_tensors, output_size=(H, W))
    return depth[0].cpu().numpy() > 0


def draw_mesh(img, mask, color=GREEN, alpha=0.45, thickness=2):
    if not mask.any():
        return
    blended = alpha * np.array(color, dtype=np.float32) + (1 - alpha) * img[mask].astype(np.float32)
    img[mask] = np.clip(blended, 0, 255).astype(img.dtype)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--interp_pkl', default=None,
                     help='defaults to fp_occlusion_interp/data/{seq}_all.pkl - used ONLY for occlusion segments, not pose')
    ap.add_argument('--pose_pth', default='output/opt/cari4d-release+step031397_postproc-hy3d3-postproc/Date03_Sub03_chairblack_lift.pth',
                     help='CARI4D baseline (raw FP input, no occlusion-interpolation) .pth to take pose_abs/frames from - '
                          'deliberately NOT the occlusion-interpolated pose, since that pose jumps around inside the '
                          'occlusion segment and would defeat the point of a video meant to show detection, not smoothing')
    ap.add_argument('--fp_pkl', default=None, help='defaults to data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl - source of the real visibility score')
    ap.add_argument('--vis_thres', type=float, default=0.5)
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--start_frame', type=int, default=0)
    ap.add_argument('--end_frame', type=int, default=None, help='inclusive; defaults to last frame')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resize', type=float, default=0.5)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    interp_pkl = args.interp_pkl or f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{args.seq}_all.pkl'
    interp_data = joblib.load(interp_pkl)
    segments = interp_data['interp_segments']

    fp_pkl = args.fp_pkl or f'data/behave_date03_fresh/fp-hy3d3-unidepth/{args.seq}_all.pkl'
    vis = joblib.load(fp_pkl)['visibility'].reshape(-1)

    baseline = torch.load(args.pose_pth, weights_only=False, map_location='cpu')['pr']
    frames = baseline['frames']  # e.g. 'Date03_Sub03_chairblack_lift/t0003.000'
    T = len(frames)
    poses = baseline['pose_abs'].numpy()  # (T,4,4) CARI4D baseline pose (no occlusion-interpolation)
    assert T == len(interp_data['frames']), 'baseline pth and interp pkl frame counts must match to reuse segment indices'
    occ_mask = np.zeros(T, dtype=bool)
    for s, e in segments:
        occ_mask[s:e] = True
    end_frame = args.end_frame if args.end_frame is not None else T - 1
    print(f'{args.seq}: {T} frames total, rendering [{args.start_frame},{end_frame}], '
          f'{len(segments)} occlusion segment(s) = {segments}')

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

    os.makedirs(osp.dirname(args.out), exist_ok=True)
    writer = imageio.get_writer(args.out, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(args.start_frame, end_frame + 1):
        R, t = poses[i, :3, :3], poses[i, :3, 3]
        t_query = float(frames[i].split('/')[-1][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        mask = render_mask(glctx, mesh_tensors, K, H, W, R, t)

        panel_nonocc = img_orig.copy()
        panel_occ = img_orig.copy()
        if occ_mask[i]:
            draw_mesh(panel_occ, mask, color=RED)
        else:
            draw_mesh(panel_nonocc, mask, color=GREEN)

        tag = 'OCCLUDED' if occ_mask[i] else 'CLEAR'
        v = float(vis[i])
        cmp = '<' if v < args.vis_thres else '>='
        vis_str = f'vis={v:.2f} {cmp} {args.vis_thres}'
        for panel, label in [
            (img_orig, '1) original video'),
            (panel_nonocc, f'2) non-occlusion region ({vis_str})' if not occ_mask[i] else '2) non-occlusion region'),
            (panel_occ, f'3) occlusion region ({vis_str})' if occ_mask[i] else '3) occlusion region'),
        ]:
            cv2.putText(panel, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img_orig, f'frame {i} {frames[i]} [{tag}]  {vis_str}',
                    (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, panel_nonocc, panel_occ], axis=1)
        if args.resize != 1.0:
            composite = cv2.resize(composite, None, fx=args.resize, fy=args.resize, interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if (i - args.start_frame) % 100 == 0:
            print(f'{i}/{end_frame} rendered')

    writer.close()
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
