#!/usr/bin/env python3
"""
4-column raw-vs-corrected-vs-GT comparison video: (1) the original color
video, unmodified; (2) ONLY the raw FP mesh overlaid, red; (3) ONLY the
corrected (Track1 / Track2 / Track1+2) mesh overlaid, green; (4) ONLY the GT
(mocap) mesh overlaid, blue. Same as track2_hand_attach/render_raw_vs_new_3col.py
plus a separate GT panel.

Reuses render_raw_vs_new_3col.py's render_mask/draw_mesh (Utils.nvdiffrast_render)
and track2_hand_attach/_common.py's load_seq for the GT pose (output/gt/{seq}.pth,
aligned to the FP frame axis - same GT the fplevel eval scripts use). GT is
rendered with the same Hy3D *_align.obj mesh as the FP poses: for BEHAVE that
mesh is already aligned with GT (see run_horefine.py, center = 0 for non-wild).
Frames without GT get a "no GT" label on panel 4.

Usage:
  python experiments/track1_track2_reproduction/render_raw_vs_new_vs_gt_4col.py \
      --seq Date03_Sub03_chairblack_lift \
      --interp_pkl experiments/track1_track2_reproduction/out_combined/Date03_Sub03_chairblack_lift_all_v4combined.pkl \
      --label track1+2 \
      --out_dir experiments/track1_track2_reproduction/videos_with_gt
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

sys.path.append(os.getcwd())
sys.path.append('experiments/track1_track2_reproduction/track2_hand_attach')

import cv2
import imageio
import joblib
import numpy as np
import trimesh
import nvdiffrast.torch as dr

import Utils
from behave_data.video_reader import VideoController
from behave_data.utils import get_intrinsics_unified
from render_raw_vs_new_3col import render_mask, draw_mesh, RED, GREEN
from _common import load_seq

BLUE = (60, 120, 255)  # GT, RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--interp_pkl', required=True, help='pkl with fp_poses_raw (raw FP) and fp_poses (corrected)')
    ap.add_argument('--label', required=True, help='name of the correction shown on panel 3, e.g. track1 / track2 / track1+2')
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--start_frame', type=int, default=0)
    ap.add_argument('--end_frame', type=int, default=None)
    ap.add_argument('--out_dir', default='experiments/track1_track2_reproduction/videos_with_gt')
    ap.add_argument('--out_name', default=None)
    ap.add_argument('--resize', type=float, default=0.5)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--occ_from_raw', action='store_true',
                    help='put raw FP back into interp_segments on panel 3 (e.g. Track1 pkls, whose occlusion '
                         'segments still hold the old occlusion-only spline) so panel 3 shows only the '
                         'non-occlusion change')
    args = ap.parse_args()

    data = joblib.load(args.interp_pkl)
    frames = data['frames']
    T = len(frames)
    raw_poses = data['fp_poses_raw'][:, 0]
    new_poses = data['fp_poses'][:, 0].copy()
    if args.occ_from_raw:
        for s, e in data['interp_segments']:
            new_poses[s:e] = raw_poses[s:e]
        print(f'occ_from_raw: panel 3 uses raw FP inside {data["interp_segments"]}')
    end_frame = args.end_frame if args.end_frame is not None else T - 1

    views_map = json.load(open(args.views_map))
    kid = int(views_map[args.seq].lstrip('k'))

    gt = load_seq(args.seq, views_map)
    assert gt['T'] == T, f'GT/FP frame count mismatch: {gt["T"]} vs {T}'
    gt_R, gt_t, has_gt = gt['gt_R'], gt['gt_t'], gt['has_gt']

    mesh_matches = sorted(glob.glob(osp.join(args.mesh_root, f'{args.seq}_t*_k*_rgba')))
    assert mesh_matches, f'no mesh dir found under {args.mesh_root} for {args.seq}'
    mesh_dir = mesh_matches[0]
    mesh_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    mesh = trimesh.load(mesh_obj, process=False)
    mesh_tensors = Utils.make_mesh_tensors(mesh)
    glctx = dr.RasterizeCudaContext()
    print(f'{args.seq}: {T} frames ({int(has_gt.sum())} with GT), rendering [{args.start_frame},{end_frame}], mesh: {mesh_obj}')

    K = get_intrinsics_unified('behave', args.seq, kid, wild_video=False)
    controller = VideoController(osp.join(args.video_root, f'{args.seq}.{kid}.color.mp4'))

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.label.replace('+', '_') + ('_occraw' if args.occ_from_raw else '')
    out_name = args.out_name or f'{args.seq}_raw_vs_{tag}_vs_gt_4col.mp4'
    out_path = osp.join(args.out_dir, out_name)
    writer = imageio.get_writer(out_path, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(args.start_frame, end_frame + 1):
        t_query = float(frames[i][1:]) if '/' not in frames[i] else float(frames[i].split('/')[-1][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        panel_raw = img_orig.copy()
        panel_new = img_orig.copy()
        panel_gt = img_orig.copy()
        draw_mesh(panel_raw, render_mask(glctx, mesh_tensors, K, H, W, raw_poses[i, :3, :3], raw_poses[i, :3, 3]), RED)
        draw_mesh(panel_new, render_mask(glctx, mesh_tensors, K, H, W, new_poses[i, :3, :3], new_poses[i, :3, 3]), GREEN)
        if has_gt[i]:
            draw_mesh(panel_gt, render_mask(glctx, mesh_tensors, K, H, W, gt_R[i], gt_t[i]), BLUE)
            gt_label = '4) GT (blue)'
        else:
            gt_label = '4) GT (blue) - no GT for this frame'

        for panel, label in [(img_orig, '1) original'), (panel_raw, '2) raw FP (red)'),
                             (panel_new, f'3) {args.label} (green)'), (panel_gt, gt_label)]:
            cv2.putText(panel, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, panel_raw, panel_new, panel_gt], axis=1)
        if args.resize != 1.0:
            composite = cv2.resize(composite, None, fx=args.resize, fy=args.resize, interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if (i - args.start_frame) % 200 == 0:
            print(f'{i}/{end_frame} rendered')

    writer.close()
    print(f'wrote {out_path}')


if __name__ == '__main__':
    main()
