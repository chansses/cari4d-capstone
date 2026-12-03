#!/usr/bin/env python3
"""
Post-optimization (Step6 output) comparison: reads pose_abs from up to 3
opt_refineout.py .pth outputs directly (real Hunyuan3D mesh + nvdiffrast +
VideoController, same rendering approach as render_occlusion_raw_vs_v3.py),
one color-coded panel per method, restricted to a given frame window.

Usage:
  python experiments/skip_coconet_ablation/render_postopt_compare.py \
      --seq Date03_Sub03_chairblack_lift \
      --pth baseline=output/opt/.../Date03_Sub03_chairblack_lift.pth \
      --pth handattach_coconet=output/opt/.../Date03_Sub03_chairblack_lift.pth \
      --pth skipCN_combined=experiments/skip_coconet_ablation/output_opt/.../Date03_Sub03_chairblack_lift.pth \
      --start 240 --end 320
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
import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr

import Utils
from behave_data.video_reader import VideoController
from behave_data.utils import get_intrinsics_unified


COLORS = [(255, 60, 60), (60, 220, 60), (60, 140, 255), (220, 60, 220)]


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


def load_pth_poses(path):
    d = torch.load(path, map_location='cpu', weights_only=False)
    pr = d['pr']
    frames = pr['frames']
    pose_abs = pr['pose_abs']
    pose_abs = pose_abs.numpy() if torch.is_tensor(pose_abs) else np.array(pose_abs)
    step = pr['train_state'].step if pr.get('train_state') is not None else 'final'
    return frames, pose_abs, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--pth', action='append', required=True, help='name=path, repeatable, up to 4')
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--end', type=int, required=True)
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--out_dir', default='experiments/skip_coconet_ablation/verify')
    ap.add_argument('--resize', type=float, default=0.45)
    ap.add_argument('--fps', type=float, default=15.0)
    args = ap.parse_args()

    methods = []
    for spec in args.pth:
        name, path = spec.split('=', 1)
        frames, pose_abs, step = load_pth_poses(path)
        print(f'{name}: step={step}, {len(frames)} frames, from {path}')
        methods.append((name, frames, pose_abs))

    ref_frames = methods[0][1]
    T = len(ref_frames)
    for name, frames, _ in methods[1:]:
        assert frames == ref_frames, f'{name} frame list mismatch vs {methods[0][0]}'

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
    names_tag = '_'.join(n for n, _, _ in methods)
    out_mp4 = osp.join(args.out_dir, f'{args.seq}_{args.start}_{args.end}_{names_tag}.mp4')
    writer = imageio.get_writer(out_mp4, 'FFMPEG', fps=args.fps, macro_block_size=None)

    for i in range(max(0, args.start), min(T, args.end)):
        frame_tag = ref_frames[i].split('/')[-1]  # e.g. 't0010.833'
        t_query = float(frame_tag.lstrip('t'))
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        poses = []
        for name, frames, pose_abs in methods:
            poses.append((pose_abs[i, :3, :3], pose_abs[i, :3, 3]))
        masks = render_masks_n(glctx, mesh_tensors, K, H, W, poses)

        panels = [img_orig]
        for (name, _, _), mask, color_c in zip(methods, masks, COLORS):
            panel = img_orig.copy()
            draw_one_mask(panel, mask, color_c)
            panels.append(panel)

        header = f'{args.seq} frame {i}/{T} {ref_frames[i]}'
        for panel, label in zip(panels, ['1) original'] + [f'{j + 2}) {n}' for j, (n, _, _) in enumerate(methods)]):
            cv2.putText(panel, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(panels[0], header, (15, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate(panels, axis=1)
        if args.resize != 1.0:
            new_w = int(round(composite.shape[1] * args.resize / 2) * 2)
            new_h = int(round(composite.shape[0] * args.resize / 2) * 2)
            composite = cv2.resize(composite, (new_w, new_h), interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

    writer.close()
    print(f'wrote {out_mp4}')


if __name__ == '__main__':
    main()
