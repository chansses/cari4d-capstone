#!/usr/bin/env python3
"""
opt_refineout.py (Step 6) writes each sequence's result to its own,
differently-named folder: output/opt/cari4d-release+step031397_<seq>_postproc-hy3d3-<seq>_postproc/<seq>.pth
tools/eval_normalize.py expects one flat folder containing <seq>.pth for every
sequence being evaluated. This symlinks the per-sequence outputs into a single
folder so eval_normalize.py can be run once over the whole set.

Usage:
  python scripts/collect_date03_eval_results.py --split_file splits/selected-views-62seqs.json \
      --out_dir output/opt/date03_postproc_collected

Then:
  python tools/eval_normalize.py split_file=splits/selected-views-62seqs.json \
      result_dir=output/opt/date03_postproc_collected
"""
import argparse
import json
import os
import os.path as osp

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split_file', default='splits/selected-views-62seqs.json')
    ap.add_argument('--seqs', default=None, help='comma-separated explicit sequence list, overrides --split_file')
    ap.add_argument('--out_dir', default='output/opt/date03_postproc_collected')
    args = ap.parse_args()

    if args.seqs:
        seqs = [s.strip() for s in args.seqs.split(',') if s.strip()]
    else:
        seqs = json.load(open(osp.join(ROOT, args.split_file)))['test']

    out_dir = osp.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    found, missing = [], []
    for seq in seqs:
        src = osp.join(ROOT, 'output/opt', f'cari4d-release+step031397_{seq}_postproc-hy3d3-{seq}_postproc', f'{seq}.pth')
        dst = osp.join(out_dir, f'{seq}.pth')
        if not osp.isfile(src):
            missing.append(seq)
            continue
        if osp.islink(dst) or osp.isfile(dst):
            os.remove(dst)
        os.symlink(src, dst)
        found.append(seq)

    print(f'linked {len(found)}/{len(seqs)} sequences into {out_dir}')
    if missing:
        print(f'missing (Step 6 not finished yet, {len(missing)}): {missing}')


if __name__ == '__main__':
    main()
