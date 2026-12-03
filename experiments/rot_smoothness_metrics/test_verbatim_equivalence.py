#!/usr/bin/env python3
"""
Proof that metrics.py's acc_ot()/jitter_ot() are numerically identical to
tools/eval_normalize.py's own acc_ot/jitter_ot computation, not just
"the same formula" by claim.

How: build random pose_abs tensors, wrap them in the SAME dict shape
eval_1seq() uses (data_gt_chunk['pose_abs'], data_pr_chunk['pose_abs']),
and run the ORIGINAL code TEXT copy-pasted unmodified from
tools/eval_normalize.py lines 190-195 and 210-213 right here inline. Then
run metrics.py's acc_ot()/jitter_ot() on the exact same tensors and assert
the two outputs are identical (not just close - the arithmetic is literally
the same operations in the same order, so this should be exact).

This does not import tools/eval_normalize.py (it has heavy pipeline
dependencies - SMPL models, trainer config, etc. - that aren't needed just
to check this one piece of arithmetic); it reproduces the exact original
source text as a standalone snippet instead.

Usage:
  python experiments/rot_smoothness_metrics/test_verbatim_equivalence.py
"""
import numpy as np
import torch

from metrics import acc_ot, jitter_ot


def original_acc_ot(data_gt_chunk, data_pr_chunk):
    """Copied verbatim from tools/eval_normalize.py eval_1seq(), lines 190-195."""
    acc_ot_gt = data_gt_chunk['pose_abs'][:-2, :3, 3] - 2 * data_gt_chunk['pose_abs'][1:-1, :3, 3] + data_gt_chunk['pose_abs'][2:, :3, 3]
    acc_ot_pr = data_pr_chunk['pose_abs'][:-2, :3, 3] - 2 * data_pr_chunk['pose_abs'][1:-1, :3, 3] + data_pr_chunk['pose_abs'][2:, :3, 3]
    acc_o = torch.sum((acc_ot_pr - acc_ot_gt) ** 2, -1).sqrt().cpu().numpy()
    # append 1st to front and last to end
    acc_o = np.concatenate([acc_o[0:1], acc_o, acc_o[-1:]], 0)
    return acc_o


def original_jitter_ot(data_pr_chunk):
    """Copied verbatim from tools/eval_normalize.py eval_1seq(), lines 210-213."""
    jitter_ot = torch.norm(data_pr_chunk['pose_abs'][3:, :3, 3] - 3 * data_pr_chunk['pose_abs'][2:-1, :3, 3] + 3 * data_pr_chunk['pose_abs'][1:-2, :3, 3] - data_pr_chunk['pose_abs'][:-3, :3, 3], dim=-1).cpu().numpy()
    # repeat 1st element twice to front and last element once to back
    jitter_ot = np.concatenate([jitter_ot[0:1].repeat(2), jitter_ot, jitter_ot[-1:]], 0)
    return jitter_ot


def main():
    torch.manual_seed(0)
    T = 200
    pose_gt = torch.eye(4).unsqueeze(0).repeat(T, 1, 1)
    pose_pr = torch.eye(4).unsqueeze(0).repeat(T, 1, 1)
    pose_gt[:, :3, 3] = torch.randn(T, 3).cumsum(0)  # random smooth-ish trajectory
    pose_pr[:, :3, 3] = pose_gt[:, :3, 3] + 0.05 * torch.randn(T, 3)

    data_gt_chunk = {'pose_abs': pose_gt}
    data_pr_chunk = {'pose_abs': pose_pr}

    acc_orig = original_acc_ot(data_gt_chunk, data_pr_chunk)
    acc_mine = acc_ot(pose_pr, pose_gt)
    jit_orig = original_jitter_ot(data_pr_chunk)
    jit_mine = jitter_ot(pose_pr)

    print(f'acc_ot:    shape {acc_orig.shape}, max|orig-mine| = {np.abs(acc_orig - acc_mine).max():.3e}, exact match = {np.array_equal(acc_orig, acc_mine)}')
    print(f'jitter_ot: shape {jit_orig.shape}, max|orig-mine| = {np.abs(jit_orig - jit_mine).max():.3e}, exact match = {np.array_equal(jit_orig, jit_mine)}')

    assert np.array_equal(acc_orig, acc_mine), 'acc_ot does NOT match tools/eval_normalize.py bit-for-bit'
    assert np.array_equal(jit_orig, jit_mine), 'jitter_ot does NOT match tools/eval_normalize.py bit-for-bit'
    print('PASS: metrics.py acc_ot/jitter_ot are bit-for-bit identical to tools/eval_normalize.py')


if __name__ == '__main__':
    main()
