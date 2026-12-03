#!/usr/bin/env python3
import argparse
import sys
sys.path.insert(0, "/mnt/user2/chanse0727/chanse/CARI4D")
import os
os.chdir("/mnt/user2/chanse0727/chanse/CARI4D")

import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def check(seq, pkl_path, pad=3, thres=25.0, gt_root="output/gt"):
    fp = joblib.load(pkl_path)
    frames = fp["frames"]
    T = len(frames)
    R_all = fp["fp_poses"][:, 0, :3, :3]
    segs = fp["interp_segments"]

    gt_path = f"{gt_root}/{seq}.pth"
    gt_R_map = {}
    if os.path.isfile(gt_path):
        gtd = torch.load(gt_path, weights_only=False, map_location="cpu")["gt"]
        gt_frames = gtd["frames"]
        gt_pose = gtd["pose_abs"]
        gt_pose = gt_pose.numpy() if torch.is_tensor(gt_pose) else np.array(gt_pose)
        for i, f in enumerate(gt_frames):
            gt_R_map[f.split("/")[-1]] = gt_pose[i, :3, :3]

    n_checked, n_flagged, worst = 0, 0, (0.0, None)
    flagged_segments = []
    for a, b in segs:
        n_checked += 1
        lo, hi = max(0, a - pad), min(T, b + pad)
        seg_R = R_all[lo:hi]
        if len(seg_R) < 2:
            continue
        rel = np.matmul(seg_R[:-1].transpose(0, 2, 1), seg_R[1:])
        step = Rotation.from_matrix(rel).magnitude() * 180 / np.pi
        max_step = float(step.max())
        if max_step > worst[0]:
            worst = (max_step, (a, b))
        if max_step > thres:
            n_flagged += 1
            worst_local = lo + int(np.argmax(step))
            gt_errs = []
            if gt_R_map:
                probe_frames = [f for f in range(a, b) if frames[f] in gt_R_map][:3]
                for f in probe_frames:
                    err = Rotation.from_matrix(R_all[f].T @ gt_R_map[frames[f]]).magnitude() * 180 / np.pi
                    gt_errs.append((f, round(err, 1)))
            flagged_segments.append({
                "seg": (a, b), "max_step_deg": round(max_step, 1),
                "worst_frame_pair": (worst_local, worst_local + 1),
                "gt_errs_sample": gt_errs,
            })

    print(f"{seq}: {n_checked} segments checked, {n_flagged} flagged (>{thres}deg), worst={worst[0]:.1f}deg at seg {worst[1]}")
    for fs in flagged_segments:
        seg_s = fs["seg"]
        ms = fs["max_step_deg"]
        wp = fs["worst_frame_pair"]
        ge = fs["gt_errs_sample"]
        line = "  seg " + str(seg_s) + ": max_step=" + str(ms) + "deg at frames " + str(wp) + ", GT errs sample=" + str(ge)
        print(line)
    return {"seq": seq, "n_checked": n_checked, "n_flagged": n_flagged,
            "worst_deg": worst[0], "worst_seg": worst[1], "flagged": flagged_segments}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--thres", type=float, default=25.0)
    args = ap.parse_args()
    check(args.seq, args.pkl, pad=args.pad, thres=args.thres)
