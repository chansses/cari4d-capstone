#!/usr/bin/env python3
"""
Full-sequence visual + numeric comparison of raw FoundationPose (Step 4c)
object pose vs. the occlusion-only interpolated pose from
interpolate_object_pose.py, rendered on top of the ACTUAL original color
video for every frame (not just the occluded segments, and not a
downsampled preview) - so it's possible to see, frame by frame, exactly
where the two poses agree (should be everywhere outside the occlusion
segments, by construction) and by how much they diverge inside them.

Does not touch anything under data/ or prep/ - only reads existing pipeline
outputs (raw FP pkl via the interp pkl's 'fp_poses_raw' field, the aligned
Hunyuan3D mesh, the original color video) via the same classes/utilities the
real pipeline uses (behave_data.video_reader.VideoController,
behave_data.utils.get_intrinsics_unified, Utils.make_mesh_tensors /
Utils.nvdiffrast_render - the same nvdiffrast rasterizer prep/fp_filter_2dir.py
uses to compute FP's own 'visibility' score) rather than reimplementing
frame-time lookup, camera intrinsics, or mesh rendering by hand.

For each frame this rasterizes the ACTUAL aligned mesh (not a bounding box)
at the raw FP pose and at the interpolated pose (FP poses for this pipeline
are already expressed in the tracking camera's own frame - see
render_fp_nlf.py's identical usage of fp_poses directly with K, no extra
world-to-camera step), each drawn as a translucent filled silhouette plus a
crisp outline - red = raw FP, green = interpolated. A bounding-box proxy
was tried first but is a poor visual/quantitative proxy for "does the
object silhouette actually match" since it's much larger than the mesh and
barely reacts to rotation; a bare outline was tried next but reads poorly
on a coincident/near-identical silhouette - hence a filled mesh silhouette.

Output is a 3-column side-by-side video per frame: (1) the original color
frame, unmodified; (2) the two mesh silhouettes alone on a plain black
background, with no video underneath - isolates the geometry comparison
from the scene; (3) the same silhouettes overlaid on the original frame -
the "does this line up with reality" view.

Usage:
  python experiments/fp_occlusion_interp/render_full_compare.py \
      --seq Date03_Sub03_chairblack_lift \
      --out_dir experiments/fp_occlusion_interp/verify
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
    """Rasterize the real mesh at the raw FP pose and the interpolated pose
    (one batched nvdiffrast call, same rasterizer prep/fp_filter_2dir.py's
    render_IoUs uses for FP's own visibility score) and return each pose's
    silhouette as a (H, W) bool mask."""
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
    """Translucent flat-color fill over the mesh silhouette, so the real
    mesh shape (not just its outline) is visible against the video frame."""
    if not mask.any():
        return
    blended = (alpha * np.array(color, dtype=np.float32) + (1 - alpha) * img[mask].astype(np.float32))
    img[mask] = np.clip(blended, 0, 255).astype(img.dtype)


def draw_mask_outline(img, mask, color, thickness=2):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)


RED = (255, 60, 60)    # raw FP
GREEN = (60, 220, 60)  # interpolated


def draw_both_masks(img, mask_raw, mask_new):
    draw_mask_fill(img, mask_raw, RED)
    draw_mask_fill(img, mask_new, GREEN)
    draw_mask_outline(img, mask_raw, RED)
    draw_mask_outline(img, mask_new, GREEN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--interp_pkl', default=None, help='defaults to experiments/fp_occlusion_interp/data/{seq}_all.pkl')
    ap.add_argument('--video_root', default='data/behave_date03_fresh/videos')
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--views_map', default='splits/selected-views-map.json')
    ap.add_argument('--out_dir', default='experiments/fp_occlusion_interp/verify')
    ap.add_argument('--resize', type=float, default=0.5, help='output video frame scale factor (source is 2048x1536)')
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()

    interp_pkl = args.interp_pkl or f'experiments/fp_occlusion_interp/data/{args.seq}_all.pkl'
    data = joblib.load(interp_pkl)
    frames = data['frames']
    T = len(frames)
    raw_poses = data['fp_poses_raw'][:, 0]  # (T,4,4) - single tracked camera
    new_poses = data['fp_poses'][:, 0]
    segments = data['interp_segments']
    occ_mask = np.zeros(T, dtype=bool)
    for s, e in segments:
        occ_mask[s:e] = True
    print(f'{args.seq}: {T} frames, {len(segments)} occlusion segment(s) covering {int(occ_mask.sum())} frames')

    views_map = json.load(open(args.views_map))
    kid = int(views_map[args.seq].lstrip('k'))
    print(f'kid (tracked camera) = {kid}')

    mesh_matches = sorted(glob.glob(osp.join(args.mesh_root, f'{args.seq}_t*_k*_rgba')))
    assert mesh_matches, f'no mesh dir found under {args.mesh_root} for {args.seq}'
    mesh_dir = mesh_matches[0]
    mesh_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    mesh = trimesh.load(mesh_obj, process=False)
    mesh_tensors = Utils.make_mesh_tensors(mesh)
    glctx = dr.RasterizeCudaContext()
    print(f'mesh: {mesh_obj} ({len(mesh.vertices)} verts), nvdiffrast mesh_tensors + context ready')

    K = get_intrinsics_unified('behave', args.seq, kid, wild_video=False)

    controller = VideoController(osp.join(args.video_root, f'{args.seq}.{kid}.color.mp4'))

    os.makedirs(args.out_dir, exist_ok=True)
    out_mp4 = osp.join(args.out_dir, f'{args.seq}_full_compare.mp4')
    writer = imageio.get_writer(out_mp4, 'FFMPEG', fps=args.fps, macro_block_size=None)

    transl_diff = np.zeros(T)
    rot_diff_deg = np.zeros(T)

    for i in range(T):
        R_raw, t_raw = raw_poses[i, :3, :3], raw_poses[i, :3, 3]
        R_new, t_new = new_poses[i, :3, :3], new_poses[i, :3, 3]
        transl_diff[i] = float(np.linalg.norm(t_raw - t_new))
        rel = R_raw.T @ R_new
        rot_diff_deg[i] = float(Rotation.from_matrix(rel).magnitude() * 180 / np.pi)

        t_query = float(frames[i][1:])
        actual_time = controller.get_closest_time(t_query)
        color = controller.get_closest_frame(actual_time)
        img_orig = np.ascontiguousarray(color[:, :, :3])
        H, W = img_orig.shape[:2]

        mask_raw, mask_new = render_masks(glctx, mesh_tensors, K, H, W, R_raw, t_raw, R_new, t_new)

        img_mesh_only = np.zeros_like(img_orig)
        draw_both_masks(img_mesh_only, mask_raw, mask_new)

        img_overlay = img_orig.copy()
        draw_both_masks(img_overlay, mask_raw, mask_new)

        tag = 'OCCLUDED' if occ_mask[i] else 'ok'
        header = (f'{args.seq} frame {i}/{T} {frames[i]} [{tag}]  '
                  f'd_t={transl_diff[i]:.3f}m  d_R={rot_diff_deg[i]:.1f}deg')
        for panel, label in [(img_orig, '1) original'), (img_mesh_only, '2) mesh only (red=raw green=interp)'), (img_overlay, '3) overlay')]:
            cv2.putText(panel, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img_orig, header, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        composite = np.concatenate([img_orig, img_mesh_only, img_overlay], axis=1)
        if args.resize != 1.0:
            composite = cv2.resize(composite, None, fx=args.resize, fy=args.resize, interpolation=cv2.INTER_AREA)
        writer.append_data(composite)

        if i % 200 == 0:
            print(f'{i}/{T} frames rendered')

    writer.close()
    print(f'wrote {out_mp4}')

    diff_out = osp.join(args.out_dir, f'{args.seq}_full_framediff.json')
    json.dump({
        'seq': args.seq,
        'num_frames': T,
        'occluded_frame_idx': np.where(occ_mask)[0].tolist(),
        'transl_diff_m': transl_diff.tolist(),
        'rot_diff_deg': rot_diff_deg.tolist(),
    }, open(diff_out, 'w'))
    print(f'wrote per-frame diff to {diff_out}')

    n_nonzero = int((transl_diff > 1e-6).sum())
    print(f'frames with nonzero raw-vs-interp diff: {n_nonzero}/{T} '
          f'(should equal total occluded frames = {int(occ_mask.sum())})')
    print(f'max transl diff = {transl_diff.max():.3f}m, max rot diff = {rot_diff_deg.max():.1f}deg')


if __name__ == '__main__':
    main()
