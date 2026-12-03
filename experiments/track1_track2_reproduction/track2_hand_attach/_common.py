"""
Small shared utilities used by hand_attach_v4.py / hand_attach_v5.py.

Factored out of an earlier, ultimately-rejected experimental script
(`train_eval.py`, a Transformer-based occlusion-filling approach tried before
landing on hand-rigid-attachment) — only the two things hand-attach actually
needs (`REPO`, `load_seq`) are kept here. There is no Transformer/training
code in this file; `load_seq` just loads FoundationPose + NLF + GT data for
one sequence into plain numpy arrays.

`motion_metrics` is copied verbatim from `motion_metric.py` (that file also
had an `eval_seq` helper that pulled in `REPO`/`load_seq` for a standalone
CLI report; that part isn't needed by hand_attach_v4/v5 and was dropped here
since only `motion_metrics` itself is imported by them).
"""
import os.path as osp

import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))


def load_seq(seq, views_map):
    """Load one sequence's raw FoundationPose object pose, NLF human motion,
    and (where available) real mocap GT, aligned to a single frame axis.

    Returns a dict with T, vis, obj_R/obj_t (FP), hum_root/hum_t (NLF),
    gt_R/gt_t/has_gt (GT, zero-filled where GT isn't available for a frame).
    """
    kid = int(views_map[seq].lstrip('k'))
    fp = joblib.load(f'{REPO}/data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl')
    nlf = joblib.load(f'{REPO}/data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl')
    gt = torch.load(f'{REPO}/output/gt/{seq}.pth', map_location='cpu', weights_only=False)['gt']

    frames = list(fp['frames'])
    T = len(frames)
    assert list(nlf['frames'])[:T] == frames or len(nlf['frames']) == T, f'{seq}: FP/NLF frame mismatch'
    nlf_kid_idx = nlf['kids'].index(kid)

    vis = np.asarray(fp['visibility']).reshape(-1)
    obj_R = fp['fp_poses'][:, 0, :3, :3]
    obj_t = fp['fp_poses'][:, 0, :3, 3]
    hum_root = nlf['poses'][:T, nlf_kid_idx, :3]     # rotvec, (T,3)
    hum_t = nlf['transls'][:T, nlf_kid_idx, :]       # (T,3)

    gt_idx = {f.split('/')[-1]: i for i, f in enumerate(gt['frames'])}
    gt_pose_abs = gt['pose_abs']
    if torch.is_tensor(gt_pose_abs):
        gt_pose_abs = gt_pose_abs.numpy()
    has_gt = np.array([f in gt_idx for f in frames])
    gt_R = np.zeros((T, 3, 3)); gt_t = np.zeros((T, 3))
    for i, f in enumerate(frames):
        if has_gt[i]:
            gi = gt_idx[f]
            gt_R[i] = gt_pose_abs[gi, :3, :3]
            gt_t[i] = gt_pose_abs[gi, :3, 3]

    return dict(seq=seq, T=T, vis=vis, obj_R=obj_R, obj_t=obj_t, hum_root=hum_root, hum_t=hum_t,
                gt_R=gt_R, gt_t=gt_t, has_gt=has_gt)


def _step_deg(R_seq):
    if len(R_seq) < 2:
        return np.array([])
    rel = np.matmul(R_seq[:-1].transpose(0, 2, 1), R_seq[1:])
    return Rotation.from_matrix(rel).magnitude() * 180 / np.pi


def _step_m(t_seq):
    if len(t_seq) < 2:
        return np.array([])
    return np.linalg.norm(np.diff(t_seq, axis=0), axis=-1)


def motion_metrics(pred_R, pred_t, gt_R, gt_t):
    """ratio = mean(pred step) / mean(gt step). ~0 = frozen/undershooting,
    ~1 = matches GT's motion magnitude, >1 = overshooting."""
    pr = _step_deg(pred_R); gr = _step_deg(gt_R)
    pt = _step_m(pred_t); gt_ = _step_m(gt_t)
    out = {
        'gt_rot_step_mean': float(gr.mean()) if len(gr) else None,
        'pred_rot_step_mean': float(pr.mean()) if len(pr) else None,
        'rot_step_ratio': float(pr.mean() / (gr.mean() + 1e-6)) if len(gr) else None,
        'gt_transl_step_mean': float(gt_.mean()) if len(gt_) else None,
        'pred_transl_step_mean': float(pt.mean()) if len(pt) else None,
        'transl_step_ratio': float(pt.mean() / (gt_.mean() + 1e-6)) if len(gt_) else None,
    }
    if len(pr) >= 3:
        out['rot_step_corr'] = float(np.corrcoef(pr, gr)[0, 1])
    if len(pt) >= 3:
        out['transl_step_corr'] = float(np.corrcoef(pt, gt_)[0, 1])
    return out
