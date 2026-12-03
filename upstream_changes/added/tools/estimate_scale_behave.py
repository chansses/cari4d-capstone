# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""
Metric-scale estimation for a Hunyuan3D-reconstructed object mesh, for real BEHAVE
sequences.

tools/estimate_scale_video.py's MetricScaleEstimator assumes the custom_video/wild
pipeline: it hardcodes kid=0, parses frame_time as a plain zero-padded frame index
(not BEHAVE's t{:08.3f} timestamp), and asserts scale_ratio == 1.0, which is always
false for BEHAVE's 2048px-wide frames (scale_ratio=2, see
behave_data/behave_video.py:BaseBehaveVideoData.__init__). This script reuses the
shared algorithm (tools/estimate_scale.py:estimate_metric_scale, FoundationPose-based
coarse-to-fine scale search) but loads color/depth/mask/K the same way the rest of
this session's BEHAVE work does: via each camera's own *.time.json + the packed
mask h5, with scale_ratio correctly applied to depth/mask/K (matching
prep/align_nlf2unidepth.py's convention) instead of assumed away.

Usage:
    python tools/estimate_scale_behave.py \
        --video data/behave_date02_fresh/videos/Date02_Sub02_yogamat.1.color.mp4 \
        --masks_root data/behave_date02_fresh/masks_h5 \
        --hy3d_root data/behave_date02_fresh/meshes \
        --frame_time t0003.000 \
        --kid 1 \
        --outdir data/behave_date02_fresh/meshes-metric
"""
import argparse
import json
import os
import os.path as osp
import shutil
from glob import glob

import cv2
import h5py
import numpy as np
from videoio import Uint16Reader

from behave_data.utils import get_intrinsics_unified
from estimater import ScorePredictor, PoseRefinePredictor
import nvdiffrast.torch as dr

from tools.estimate_scale import estimate_metric_scale


def parse_args():
    p = argparse.ArgumentParser(description="BEHAVE-compatible metric scale estimation")
    p.add_argument("--video", required=True, help="Path to <seq>.<kid>.color.mp4")
    p.add_argument("--masks_root", required=True)
    p.add_argument("--hy3d_root", required=True, help="Root containing <seq>*/<seq>*_align.obj from Hunyuan3D recon")
    p.add_argument("--frame_time", required=True, help="BEHAVE timestamp, e.g. t0003.000 - should match the frame used for reconstruction")
    p.add_argument("--kid", type=int, required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--scale_ratio", type=int, default=2, help="BEHAVE 2048px-wide frames use 2 (see BaseBehaveVideoData)")
    return p.parse_args()


def seq_name_from_video(video_path):
    return osp.basename(video_path).split(".")[0]


def load_behave_color_depth(video_path, frame_time):
    """Same nearest-timestamp lookup as the rest of this session's BEHAVE scripts -
    color and depth-reg.mp4 were generated frame-for-frame in lockstep (Stage 1), so
    the same resolved frame index applies to both."""
    time_json = json.load(open(video_path.replace(".color.mp4", ".time.json")))
    frame_times = np.array(time_json["color"], dtype=float) / 1e6
    t_val = float(frame_time[1:])
    frame_num = int(np.argmin(np.abs(frame_times - t_val)))

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, color = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Failed to read color frame {frame_num} from {video_path}")
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)

    depth_path = video_path.replace(".color.mp4", ".depth-reg.mp4")
    depth_reader = Uint16Reader(depth_path)
    depth_mm = None
    for i, d in enumerate(depth_reader):
        if i == frame_num:
            depth_mm = np.array(d)
            break
    if depth_mm is None:
        raise RuntimeError(f"Failed to read depth frame {frame_num} from {depth_path}")
    return color, depth_mm, frame_num


def load_behave_object_mask(masks_root, seq_name, frame_time, kid):
    h5_path = osp.join(masks_root, f"{seq_name}_masks_k{kid}.h5")
    with h5py.File(h5_path, "r") as f:
        mask = f[f"{seq_name}/{frame_time}-k{kid}.obj_rend_mask.png"][:].astype(np.uint8) * 255
    return mask


def main():
    args = parse_args()
    seq_name = seq_name_from_video(args.video)

    hy_files = sorted(glob(f"{args.hy3d_root}/{seq_name}*/*{seq_name}*_align.obj"))
    if not hy_files:
        raise FileNotFoundError(f"no reconstructed mesh found under {args.hy3d_root}/{seq_name}*")
    hy_file_align = hy_files[0]
    print(f"Using reconstructed mesh: {hy_file_align}")

    # estimate_metric_scale() renames <...>_rgba.obj -> <...>_align.obj as ITS OWN
    # scale-corrected output (see tools/estimate_scale.py). Our mesh is already named
    # "_align.obj" (prep/run_hy3d_recon_behave.py follows the demo's final-name
    # convention directly), so feed it a "_rgba"-named copy as the raw/unscaled input
    # and let this step produce the real scale-corrected "_align.obj".
    hy_dir = osp.dirname(hy_file_align)
    hy_file_rgba = hy_file_align.replace("_align.obj", "_rgba.obj")
    if not osp.isfile(hy_file_rgba):
        shutil.copy(hy_file_align, hy_file_rgba)
        mtl_align = hy_file_align.replace(".obj", ".mtl")
        mtl_rgba = hy_file_rgba.replace(".obj", ".mtl")
        if osp.isfile(mtl_align):
            shutil.copy(mtl_align, mtl_rgba)
        # .obj references its .mtl by filename; fix the reference in the copy
        obj_text = open(hy_file_rgba).read()
        obj_text = obj_text.replace(osp.basename(mtl_align), osp.basename(mtl_rgba))
        open(hy_file_rgba, "w").write(obj_text)
        print(f"Copied raw input for scale estimation: {hy_file_rgba}")

    color, depth_mm, frame_num = load_behave_color_depth(args.video, args.frame_time)
    print(f"Resolved {args.frame_time} -> color/depth frame index {frame_num}")

    mask_o = load_behave_object_mask(args.masks_root, seq_name, args.frame_time, args.kid)

    sr = args.scale_ratio
    h, w = color.shape[:2]
    color = cv2.resize(color, (w // sr, h // sr))
    depth_mm = cv2.resize(depth_mm, (w // sr, h // sr), interpolation=cv2.INTER_NEAREST)
    mask_o = cv2.resize(mask_o, (w // sr, h // sr), interpolation=cv2.INTER_NEAREST)
    print(f"Downscaled to {color.shape[1]}x{color.shape[0]} (scale_ratio={sr}), object mask px={int((mask_o > 127).sum())}")

    camera_K = get_intrinsics_unified("behave", seq_name, args.kid, wild_video=False)
    camera_K[:2] /= sr

    os.makedirs(args.outdir, exist_ok=True)

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()

    # estimate_metric_scale() internally loops all 3 rounds (coarse -> refine -> save)
    # in a single call via its own `for i in range(3)`, breaking once the final
    # scale-corrected mesh is written - no need to call it more than once.
    estimate_metric_scale(scorer, refiner, glctx, args.outdir, hy_file_rgba, color, depth_mm, mask_o, camera_K)


if __name__ == "__main__":
    main()
