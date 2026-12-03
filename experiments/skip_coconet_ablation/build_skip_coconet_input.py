#!/usr/bin/env python3
"""
Ablation: does CoCoNet (Step 5) actually help once the camera-K bug is fixed
and human+object are already well-aligned in the shared camera coordinate
frame coming out of Step 4 (NLF+Unidepth align, FoundationPose)?

run_horefine.py (Step 5) already saves the pre-CoCoNet, raw NLF+FP-combined
pose under the 'in' key of its output .pth, alongside CoCoNet's own
refinement under 'pr'. This script does NOT recompute anything - it just
takes an existing Step 5 output .pth and builds a new .pth, in a separate
file, where 'pr' is replaced by a copy of 'in' (so opt_refineout.py's loader,
which optimizes starting from pth_data['pr'], starts directly from the raw
NLF+FP pose instead of CoCoNet's output). 'gt' and 'in' are carried over
unchanged for reference/eval.

Usage:
  python experiments/skip_coconet_ablation/build_skip_coconet_input.py \
      --step5_pth output/coconet/cari4d-release+step031397_Date03_Sub03_boxlarge_postproc/Date03_Sub03_boxlarge.pth \
      --out_pth experiments/skip_coconet_ablation/coconet_skipped/Date03_Sub03_boxlarge_postproc/Date03_Sub03_boxlarge.pth
"""
import argparse
import copy
import os
import os.path as osp

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step5_pth', required=True, help='existing Step 5 (run_horefine.py) output .pth')
    ap.add_argument('--out_pth', required=True, help='where to write the new pr:=in .pth')
    args = ap.parse_args()

    data = torch.load(args.step5_pth, weights_only=False)
    assert 'in' in data, f'{args.step5_pth} has no "in" key - was this really produced by run_horefine.py?'

    new_data = {
        'gt': data.get('gt'),
        'in': data['in'],
        # opt_refineout.py optimizes starting from pth_data['pr']; feeding it the
        # raw pre-CoCoNet pose here is the whole point of this ablation.
        'pr': copy.deepcopy(data['in']),
    }

    os.makedirs(osp.dirname(args.out_pth), exist_ok=True)
    torch.save(new_data, args.out_pth)
    print(f'wrote {args.out_pth} (pr := in, {len(new_data["in"]["frames"])} frames)')


if __name__ == '__main__':
    main()
