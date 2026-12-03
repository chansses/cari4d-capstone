# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""
Hunyuan3D object reconstruction for real BEHAVE sequences.

prep/run_hy3d_recon.py's extract_frame()/load_object_mask() assume the
custom_video/wild mask key convention (6-digit zero-padded frame index,
e.g. "000000-k0.obj_rend_mask.png"). Real BEHAVE masks (packed by
prep/pack_behave_masks.py) use the BEHAVE timestamp convention instead
(e.g. "t0003.000-k1.obj_rend_mask.png"), and the correct color frame for a
given timestamp must be looked up via each camera's own *.time.json
(cameras do not share a frame-index-to-time mapping - see
behave_data/video_reader.py:VideoController.get_closest_frame).

This script reuses crop_rgba / run_hunyuan3d / run_glb2obj from
run_hy3d_recon.py unchanged, and only replaces frame+mask loading.

Usage:
    python prep/run_hy3d_recon_behave.py \
        --video data/behave_date02_fresh/videos/Date02_Sub02_yogamat.1.color.mp4 \
        --masks_root data/behave_date02_fresh/masks_h5 \
        --hy3d_root data/behave_date02_fresh/meshes \
        --frame_time t0003.000 \
        --kid 1 \
        --blender_path /opt/blender/blender
"""
import argparse
import json
import os
import os.path as osp

import cv2
import h5py
import numpy as np

from prep.run_hy3d_recon import crop_rgba, run_hunyuan3d, run_glb2obj


def parse_args():
    parser = argparse.ArgumentParser(description="Hunyuan3D reconstruction for real BEHAVE sequences")
    parser.add_argument("--video", required=True, help="Path to <seq>.<kid>.color.mp4")
    parser.add_argument("--masks_root", required=True, help="Directory with <seq>_masks_k<kid>.h5")
    parser.add_argument("--hy3d_root", required=True, help="Output root for the reconstructed mesh")
    parser.add_argument("--frame_time", required=True,
                         help="BEHAVE timestamp of the frame to reconstruct from, e.g. t0003.000. "
                              "Pick one where the object mask is large and unoccluded.")
    parser.add_argument("--kid", type=int, required=True, help="Camera/kinect id, matches the video file")
    parser.add_argument("--blender_path", default="blender")
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=600)
    parser.add_argument("--octree_resolution", type=int, default=None,
                         help="Marching-cubes grid resolution (pipeline default 384). "
                              "Lower (e.g. 128) for a much faster but coarser mesh, useful "
                              "for verification runs; omit for final/production runs.")
    parser.add_argument("--skip_hy3d", action="store_true")
    parser.add_argument("--skip_glb2obj", action="store_true")
    return parser.parse_args()


def seq_name_from_video(video_path):
    return osp.basename(video_path).split(".")[0]


def extract_behave_frame(video_path, frame_time):
    """Load the color frame matching a BEHAVE timestamp, using that camera's own
    time.json (see behave_data/video_reader.py:VideoController.get_closest_frame) -
    NOT a naive (t - tstart) * fps formula, which is wrong per-camera (see
    the mask-packing verification write-up in this session)."""
    time_json_path = video_path.replace(".color.mp4", ".time.json")
    frame_times = np.array(json.load(open(time_json_path))["color"], dtype=float) / 1e6
    t_val = float(frame_time[1:])
    frame_num = int(np.argmin(np.abs(frame_times - t_val)))

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Failed to read frame {frame_num} (t={frame_time}) from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), frame_num


def load_behave_object_mask(masks_root, seq_name, frame_time, kid):
    h5_path = osp.join(masks_root, f"{seq_name}_masks_k{kid}.h5")
    if not osp.isfile(h5_path):
        raise FileNotFoundError(f"Mask file not found: {h5_path}")
    key = f"{seq_name}/{frame_time}-k{kid}.obj_rend_mask.png"
    with h5py.File(h5_path, "r") as f:
        if key not in f:
            raise KeyError(f"Mask key '{key}' not found in {h5_path}")
        mask = f[key][:].astype(np.uint8) * 255
    return mask


def main():
    args = parse_args()
    seq_name = seq_name_from_video(args.video)

    rgb, frame_num = extract_behave_frame(args.video, args.frame_time)
    print(f"Resolved {args.frame_time} -> color frame index {frame_num} for {args.video}")

    # naming convention matches run_hy3d_recon.py's <seq>_<frame_idx:03d>_rgba/..._align.obj -
    # fp_hy3d_2dir.py's get_template_file() globs for this pattern loosely
    # (f'{hy3d_root}/{video_prefix}*/*{video_prefix}*_align.obj'), so any
    # zero-padded suffix works; we use the resolved color-frame index.
    out_name = f"{seq_name}_{frame_num:03d}_rgba"
    outdir = osp.join(args.hy3d_root, out_name)
    obj_name = f"{seq_name}_{frame_num:03d}_align.obj"
    obj_path = osp.join(outdir, obj_name)
    rgba_path = osp.join(outdir, f"{out_name}.png")
    glb_name = f"{out_name}.glb"

    os.makedirs(outdir, exist_ok=True)

    if osp.isfile(obj_path) and not args.skip_hy3d:
        print(f"Output already exists: {obj_path}, skipping.")
        return

    print(f"Loading object mask from {args.masks_root} (frame_time={args.frame_time}, kid={args.kid})")
    mask = load_behave_object_mask(args.masks_root, seq_name, args.frame_time, args.kid)
    print(f"Object mask pixel count: {int((mask > 0).sum())}")

    rgba_img = crop_rgba(rgb, mask, margin=args.margin, crop_size=args.crop_size)
    rgba_img.save(rgba_path)
    print(f"Saved RGBA: {rgba_path}")

    if args.skip_hy3d:
        print("Skipping Hunyuan3D inference (--skip_hy3d)")
        return

    glb_path = run_hunyuan3d(rgba_img, outdir, glb_name, seed=args.seed,
                              octree_resolution=args.octree_resolution)

    if args.skip_glb2obj:
        print("Skipping GLB to OBJ conversion (--skip_glb2obj)")
        return

    run_glb2obj(glb_path, outdir, obj_name, args.blender_path)
    print(f"Done. Output: {obj_path}")


if __name__ == "__main__":
    main()
