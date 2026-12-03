#!/usr/bin/env python3
"""
Build a Step6 (learning/training/opt_refineout.py) input .pth that skips a
fresh CoCoNet (Step5, run_horefine.py) forward pass, by reusing an EXISTING
baseline Step5 output's pre-refinement `in` dict and overriding only the
object pose (`pose_abs`) with the Track1+2 combined result.

Why this is valid (confirmed by reading run_horefine.py directly): every
field written into `in` EXCEPT `contact_logits` is a straight pass-through
from Step3 (NLF + Unidepth alignment) or the FP input itself - none of it is
actually computed by CoCoNet's forward pass. `contact_logits` is copied
verbatim from CoCoNet's own contact-prediction head, `output['contact']`,
into `pr`, `gt`, AND `in` alike (see run_horefine.py's data_in[...] block).
So reusing an existing baseline Step5 run's `in` dict keeps real predicted
contact info while letting us swap in a different, already-computed object
pose (Track1+2's combined output) without paying for another CoCoNet pass.

This does NOT literally skip Step5 - it requires that Step5 was already run
once for this sequence (`--baseline_step5_pth`, e.g.
output/coconet/cari4d-release+step031397_{seq}_postproc/{seq}.pth or any
other existing Step5 output for the same sequence). It just avoids running
it AGAIN for every experimental variant of the object pose.

Usage:
  python build_step5free_input.py \
      --baseline_step5_pth output/coconet/cari4d-release+step031397_postproc/Date03_Sub03_chairblack_lift.pth \
      --combined_pkl <output of combine_track1_track2.py> \
      --out_pth <output path, feed directly as opt_refineout.py's pth_file=>
"""
import argparse
import copy
import os

import joblib
import numpy as np
import torch


def _frame_tag(f):
    """Normalize a frame identifier to just its 'tXXXX.XXX' tag, regardless
    of whether it comes as 'seq/tXXXX.XXX', '/tXXXX.XXX', or 'tXXXX.XXX' -
    different pkls in this pipeline use different conventions."""
    return f.split('/')[-1].lstrip('/')


def build(baseline_step5_pth, combined_pkl_path, out_pth_path):
    data = torch.load(baseline_step5_pth, map_location='cpu', weights_only=False)
    assert 'in' in data, f'{baseline_step5_pth} has no "in" key - is this really a Step5 (run_horefine.py) output?'
    in_dict = copy.deepcopy(data['in'])

    combined = joblib.load(combined_pkl_path)
    combined_fp_poses = combined['fp_poses'][:, 0]  # (T,4,4)
    combined_frames = combined['frames']

    baseline_tags = [_frame_tag(f) for f in in_dict['frames']]
    combined_tags = [_frame_tag(f) for f in combined_frames]
    combined_map = {tag: i for i, tag in enumerate(combined_tags)}

    missing = [t for t in baseline_tags if t not in combined_map]
    assert not missing, (
        f'{len(missing)} frame(s) in the baseline Step5 output have no match in the combined pkl '
        f'(first few: {missing[:5]}) - these two inputs must come from the same sequence/frame range')

    new_pose_abs = np.stack([combined_fp_poses[combined_map[t]] for t in baseline_tags], axis=0)
    old_pose_abs = in_dict['pose_abs']
    old_pose_abs = old_pose_abs.numpy() if torch.is_tensor(old_pose_abs) else np.asarray(old_pose_abs)
    changed_frac = float((np.linalg.norm(new_pose_abs - old_pose_abs, axis=(1, 2)) > 1e-6).mean())
    in_dict['pose_abs'] = torch.from_numpy(new_pose_abs).float()

    new_data = {
        'gt': data.get('gt'),
        'in': in_dict,
        # opt_refineout.py optimizes starting from pth_data['pr'] - feeding
        # it this pose-overridden 'in' here is the whole point.
        'pr': copy.deepcopy(in_dict),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_pth_path)), exist_ok=True)
    torch.save(new_data, out_pth_path)
    print(f'build_step5free_input: {len(baseline_tags)} frames, '
          f'{changed_frac * 100:.1f}% of pose_abs values changed vs baseline -> wrote {out_pth_path}')
    return new_data


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline_step5_pth', required=True)
    ap.add_argument('--combined_pkl', required=True)
    ap.add_argument('--out_pth', required=True)
    args = ap.parse_args()
    build(args.baseline_step5_pth, args.combined_pkl, args.out_pth)
