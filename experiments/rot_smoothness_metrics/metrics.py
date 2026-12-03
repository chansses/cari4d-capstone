"""Self-contained acceleration/jitter smoothness metrics for object pose
sequences. Deliberately does NOT import from tools/eval_base.py or
tools/eval_normalize.py, and nothing under tools/ or learning/ is touched -
this module is fully self-contained. Two different provenances, kept in
clearly separate sections below:

SECTION 1 - acc_ot / jitter_ot (translation): VERBATIM COPIES of the exact
torch expressions in tools/eval_normalize.py's eval_1seq(), lines 190-195
(acc_ot) and 210-213 (jitter_ot), as of 2026-08-14. Only the variable names
changed (data_gt_chunk['pose_abs'] -> pose_abs_gt, data_pr_chunk['pose_abs']
-> pose_abs_pr) because this module doesn't have those dicts - every
arithmetic operation, slice, and padding call is copy-pasted unchanged. This
guarantees numeric identity with the pipeline's own acc_ot/jitter_ot rather
than asking anyone to trust a re-derivation. See test_verbatim_equivalence.py
for a runnable proof (executes the literal original dict-based code AND
these functions on the same random tensors, asserts exact equality).

SECTION 2 - acc_or_deg / jitter_or_deg (rotation): NEW - no equivalent
exists anywhere in the pipeline. Rotation matrices aren't a vector space, so
acc_ot's literal "x(t-1) - 2x(t) + x(t+1)" can't be done on R directly.
Instead we use the frame-to-frame relative-rotation vector (so(3) angular
"velocity") omega(t) = Log(R(t)^T R(t+1)), which IS a vector, and difference
THAT: accel(t) = omega(t) - omega(t-1). This is the exact rotational
analogue of accel(t) = x(t-1) - 2x(t) + x(t+1) - both are literally "the
discrete derivative of the discrete velocity", just with velocity defined
via Log-map composition instead of subtraction. jitter_or_deg follows
jitter_ot's own convention: prediction-only, no GT term.

Padding conventions (T-2 -> T, T-3 -> T) match tools/eval_normalize.py's own
acc_ot/jitter_ot padding exactly in both sections, so results stay
index-aligned to frames.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation


# ============================================================
# SECTION 1: verbatim copy of tools/eval_normalize.py's acc_ot/jitter_ot
# ============================================================

def acc_ot(pose_abs_pr, pose_abs_gt):
    """Verbatim copy of tools/eval_normalize.py eval_1seq() lines 190-195.
    pose_abs_pr, pose_abs_gt: (T,4,4) torch tensors. Returns (T,) numpy,
    meters. Original source (data_gt_chunk/data_pr_chunk are dicts holding
    'pose_abs' there; here the tensors are passed in directly):

        acc_ot_gt = data_gt_chunk['pose_abs'][:-2, :3, 3] - 2 * data_gt_chunk['pose_abs'][1:-1, :3, 3] + data_gt_chunk['pose_abs'][2:, :3, 3]
        acc_ot_pr = data_pr_chunk['pose_abs'][:-2, :3, 3] - 2 * data_pr_chunk['pose_abs'][1:-1, :3, 3] + data_pr_chunk['pose_abs'][2:, :3, 3]
        acc_o = torch.sum((acc_ot_pr - acc_ot_gt) ** 2, -1).sqrt().cpu().numpy()
        acc_o = np.concatenate([acc_o[0:1], acc_o, acc_o[-1:]], 0)
    """
    acc_ot_gt = pose_abs_gt[:-2, :3, 3] - 2 * pose_abs_gt[1:-1, :3, 3] + pose_abs_gt[2:, :3, 3]
    acc_ot_pr = pose_abs_pr[:-2, :3, 3] - 2 * pose_abs_pr[1:-1, :3, 3] + pose_abs_pr[2:, :3, 3]
    acc_o = torch.sum((acc_ot_pr - acc_ot_gt) ** 2, -1).sqrt().cpu().numpy()
    # append 1st to front and last to end
    acc_o = np.concatenate([acc_o[0:1], acc_o, acc_o[-1:]], 0)
    return acc_o


def jitter_ot(pose_abs_pr):
    """Verbatim copy of tools/eval_normalize.py eval_1seq() lines 210-213.
    pose_abs_pr: (T,4,4) torch tensor. Returns (T,) numpy, meters. Original
    source (data_pr_chunk is a dict holding 'pose_abs' there; here the
    tensor is passed in directly):

        jitter_ot = torch.norm(data_pr_chunk['pose_abs'][3:, :3, 3] - 3 * data_pr_chunk['pose_abs'][2:-1, :3, 3] + 3 * data_pr_chunk['pose_abs'][1:-2, :3, 3] - data_pr_chunk['pose_abs'][:-3, :3, 3], dim=-1).cpu().numpy()
        jitter_ot = np.concatenate([jitter_ot[0:1].repeat(2), jitter_ot, jitter_ot[-1:]], 0)
    """
    jitter_ot_ = torch.norm(pose_abs_pr[3:, :3, 3] - 3 * pose_abs_pr[2:-1, :3, 3] + 3 * pose_abs_pr[1:-2, :3, 3] - pose_abs_pr[:-3, :3, 3], dim=-1).cpu().numpy()
    # repeat 1st element twice to front and last element once to back
    jitter_ot_ = np.concatenate([jitter_ot_[0:1].repeat(2), jitter_ot_, jitter_ot_[-1:]], 0)
    return jitter_ot_


# ============================================================
# SECTION 2: new - acc_or_deg / jitter_or_deg (rotation, no pipeline equivalent)
# ============================================================

def rotvec_step(R):
    """(T,3,3) -> (T-1,3) so(3) angular-velocity vectors between consecutive
    frames: omega(t) = Log(R(t)^T R(t+1)), in radians (axis * angle)."""
    rel = np.matmul(np.transpose(R[:-1], (0, 2, 1)), R[1:])
    return Rotation.from_matrix(rel).as_rotvec()


def rot_accel(R):
    """(T,3,3) -> (T-2,3) discrete 2nd derivative of the rotation
    trajectory, expressed as vectors in the so(3) tangent space."""
    omega = rotvec_step(R)          # (T-1,3)
    return omega[1:] - omega[:-1]   # (T-2,3)


def rot_jitter(R):
    """(T,3,3) -> (T-3,3) discrete 3rd derivative."""
    accel = rot_accel(R)            # (T-2,3)
    return accel[1:] - accel[:-1]   # (T-3,3)


def _pad_acc(a):
    """(T-2,...) -> (T,...): pad first element once to front, last once to
    back - identical in structure to Section 1's acc_ot padding (which is
    itself a verbatim copy of tools/eval_normalize.py's own padding)."""
    return np.concatenate([a[0:1], a, a[-1:]], axis=0)


def _pad_jitter(j):
    """(T-3,...) -> (T,...): repeat first element twice to front, last once
    to back - identical in structure to Section 1's jitter_ot padding."""
    return np.concatenate([j[0:1], j[0:1], j, j[-1:]], axis=0)


def acc_or_deg(pred_R, gt_R):
    """Rotation acceleration error. (T,3,3), (T,3,3) -> (T,) degrees."""
    err = np.linalg.norm(rot_accel(pred_R) - rot_accel(gt_R), axis=-1) * 180 / np.pi
    return _pad_acc(err)


def jitter_or_deg(pred_R):
    """Rotation jitter, prediction only (no GT term). (T,3,3) -> (T,) degrees."""
    j = np.linalg.norm(rot_jitter(pred_R), axis=-1) * 180 / np.pi
    return _pad_jitter(j)
