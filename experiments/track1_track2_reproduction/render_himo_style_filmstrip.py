#!/usr/bin/env python3
"""
HIMO-paper-style (https://lvxintao.github.io/himo/) filmstrip: N evenly
spaced frames of the plain (untextured, flat grey) SMPL body + the tracked
object, rendered from a clean external camera (not the original tracking
camera) that stays centered on the person, laid out horizontally with a
timestamp under each frame - matching the reference figure's visual style
(no text captions, since this pipeline has no per-segment language
annotations to put in them; timestamps only).

Rendered with the SAME nvdiffrast machinery used everywhere else in this
repo (Utils.nvdiffrast_render's built-in use_light=True Lambertian shading
path), not pyrender - pyrender's EGL offscreen backend has no usable device
in this container (0 EGL devices found), so this reuses the working,
already-proven CUDA rasterizer instead of depending on a broken headless-GL
stack.

Usage:
  python experiments/track1_track2_reproduction/render_himo_style_filmstrip.py \
      --seq Date03_Sub03_chairblack_lift \
      --pth output/opt/cari4d-release+step031397_postproc-hy3d3-postproc/Date03_Sub03_chairblack_lift.pth \
      --start_frame 0 --end_frame 300 --n_frames 8 \
      --out experiments/track1_track2_reproduction/Date03_Sub03_chairblack_lift_himo_style_filmstrip.png
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys

sys.path.append(os.getcwd())

import numpy as np
import torch
import trimesh
import cv2
import nvdiffrast.torch as dr
from PIL import Image, ImageDraw, ImageFont

import Utils
from lib_smpl import get_smpl

BODY_COLOR = np.array([184, 191, 204])   # flat light blue-grey, matches HIMO figure
OBJECT_COLOR = np.array([217, 89, 64])   # warm reddish-orange


def world_to_cam_lookat(eye, target, up):
    """OpenCV-convention extrinsics: +Z forward (into the scene), +X right, +Y down."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(up, forward)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward], axis=0)  # world->cam rotation
    t = -R @ eye
    return R, t


def build_combined_mesh_tensors(body_verts, body_faces, obj_verts, obj_faces):
    verts = np.concatenate([body_verts, obj_verts], axis=0).astype(np.float32)
    faces = np.concatenate([body_faces, obj_faces + len(body_verts)], axis=0).astype(np.int64)
    colors = np.concatenate([
        np.tile(BODY_COLOR, (len(body_verts), 1)),
        np.tile(OBJECT_COLOR, (len(obj_verts), 1)),
    ], axis=0).astype(np.uint8)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors, process=False)
    return Utils.make_mesh_tensors(tm)


def render_one_frame(mesh_tensors, all_verts_world, H, W, fov_deg=35.0):
    center = all_verts_world.mean(axis=0)
    radius = np.linalg.norm(all_verts_world - center, axis=-1).max()
    dist = radius * 3.2

    up_world = np.array([0.0, 1.0, 0.0])
    eye = center + np.array([0.0, -0.2, -1.0]) / np.linalg.norm([0.0, -0.2, -1.0]) * dist
    R, t = world_to_cam_lookat(eye, center, up_world)

    ob_in_cam = np.eye(4, dtype=np.float32)
    ob_in_cam[:3, :3] = R
    ob_in_cam[:3, 3] = t
    ob_in_cam = torch.from_numpy(ob_in_cam)[None].cuda().float()

    fx = fy = W / (2 * np.tan(np.radians(fov_deg) / 2))
    K = np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=np.float32)

    color, depth, normal = Utils.nvdiffrast_render(
        K=K, H=H, W=W, ob_in_cams=ob_in_cam, mesh_tensors=mesh_tensors,
        output_size=(H, W), use_light=True, light_dir=np.array([0.3, 0.6, 0.8]),
        w_ambient=0.55, w_diffuse=0.55)

    color = color[0].clamp(0, 1).cpu().numpy()
    mask = (depth[0] > 0).cpu().numpy()
    img = np.full((H, W, 3), 247, dtype=np.uint8)
    img[mask] = (color[mask] * 255).astype(np.uint8)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='Date03_Sub03_chairblack_lift')
    ap.add_argument('--pth', required=True)
    ap.add_argument('--mesh_root', default='data/behave-recon-meshes/behave-seqs')
    ap.add_argument('--nlf_root', default='data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth')
    ap.add_argument('--start_frame', type=int, default=0)
    ap.add_argument('--end_frame', type=int, default=300)
    ap.add_argument('--n_frames', type=int, default=8)
    ap.add_argument('--panel_size', type=int, default=380)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    d = torch.load(args.pth, weights_only=False, map_location='cpu')['pr']
    smpl_pose = d['smpl_pose'].numpy()
    smpl_t = d['smpl_t'].numpy()
    betas = d['betas'].numpy()
    pose_abs = d['pose_abs'].numpy()
    frames = d['frames']

    import joblib
    nlf_pkl = joblib.load(f'{args.nlf_root}/{args.seq}_params.pkl')
    gender = nlf_pkl['gender']
    if isinstance(gender, (list, np.ndarray)):
        gender = gender[0]

    smpl = get_smpl(gender, hands=True, num_betas=betas.shape[-1]).cuda()
    body_faces = smpl.faces if hasattr(smpl, 'faces') else smpl.smpl_model.faces
    if torch.is_tensor(body_faces):
        body_faces = body_faces.cpu().numpy()

    mesh_matches = sorted(glob.glob(osp.join(args.mesh_root, f'{args.seq}_t*_k*_rgba')))
    mesh_dir = mesh_matches[0]
    obj_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    obj_mesh = trimesh.load(obj_obj, process=False)
    obj_verts_local = np.asarray(obj_mesh.vertices, dtype=np.float32)
    obj_faces = np.asarray(obj_mesh.faces)

    idx = np.linspace(args.start_frame, min(args.end_frame, len(frames) - 1), args.n_frames).astype(int)
    print(f'{args.seq}: rendering {len(idx)} frames at indices {idx.tolist()}')

    panels, labels = [], []
    for i in idx:
        pose_72 = smpl_pose[i:i + 1]
        pose_156 = np.concatenate([pose_72, np.zeros((1, 156 - pose_72.shape[1]), dtype=pose_72.dtype)], axis=1)
        pose_t = torch.from_numpy(pose_156).float().cuda()
        betas_t = torch.from_numpy(betas[i:i + 1]).float().cuda()
        transl_t = torch.from_numpy(smpl_t[i:i + 1]).float().cuda()
        with torch.no_grad():
            out = smpl(pose_t, betas=betas_t, transl=transl_t)
        body_verts = out[0][0].cpu().numpy()

        R, t = pose_abs[i, :3, :3], pose_abs[i, :3, 3]
        obj_verts = (obj_verts_local @ R.T) + t

        mesh_tensors = build_combined_mesh_tensors(body_verts, body_faces, obj_verts, obj_faces)
        all_verts_world = np.concatenate([body_verts, obj_verts], axis=0)
        img = render_one_frame(mesh_tensors, all_verts_world, H=args.panel_size, W=args.panel_size)
        panels.append(img)
        t_str = frames[i].split('/')[-1].lstrip('t')
        labels.append(f'{float(t_str):.2f}s')

    pad = 6
    label_h = 30
    n = len(panels)
    W = args.panel_size * n + pad * (n + 1)
    H = args.panel_size + label_h + pad * 2
    canvas = Image.new('RGB', (W, H), (247, 247, 247))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    except Exception:
        font = ImageFont.load_default()

    for k, (img, label) in enumerate(zip(panels, labels)):
        x0 = pad + k * (args.panel_size + pad)
        canvas.paste(Image.fromarray(img), (x0, pad))
        tw = draw.textlength(label, font=font)
        draw.text((x0 + args.panel_size / 2 - tw / 2, pad + args.panel_size + 4), label, fill=(30, 30, 30), font=font)

    os.makedirs(osp.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
