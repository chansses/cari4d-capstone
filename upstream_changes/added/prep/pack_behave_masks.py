# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Pack raw BEHAVE per-frame mask pngs (as released in masks-dateXX.tar) into the
per-camera h5 format expected by behave_data.behave_video.load_masks():

    <masks_root>/<seq>_masks_k<kid>.h5
        key: "<seq>/<frame_time>-k<kid>.person_mask.png"   -> (H, W) bool
        key: "<seq>/<frame_time>-k<kid>.obj_rend_mask.png" -> (H, W) bool

Raw filenames already match the key suffix exactly, so this is a straight copy.
"""
import argparse
import glob
import os
import os.path as osp

import h5py
import numpy as np
from PIL import Image


def pack_sequence(masks_raw_dir, kid, masks_root):
    seq = osp.basename(masks_raw_dir.rstrip('/'))
    pattern = osp.join(masks_raw_dir, f'*-k{kid}.*.png')
    files = sorted(glob.glob(pattern))
    assert len(files) > 0, f'no files found matching {pattern}'

    os.makedirs(masks_root, exist_ok=True)
    out_path = osp.join(masks_root, f'{seq}_masks_k{kid}.h5')
    with h5py.File(out_path, 'w') as h5f:
        for f in files:
            key = f'{seq}/{osp.basename(f)}'
            mask = np.array(Image.open(f)) > 0
            h5f.create_dataset(key, data=mask, compression='gzip', compression_opts=4)

    n_person = sum(1 for f in files if 'person_mask' in f)
    n_obj = sum(1 for f in files if 'obj_rend_mask' in f)
    print(f'packed {len(files)} masks ({n_person} person, {n_obj} obj) -> {out_path}')
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--masks_raw_dir', required=True, help='e.g. data/behave_date02_fresh/masks_raw/Date02_Sub02_yogamat')
    parser.add_argument('--kid', type=int, required=True)
    parser.add_argument('--masks_root', required=True, help='output directory for the packed h5')
    args = parser.parse_args()
    pack_sequence(args.masks_raw_dir, args.kid, args.masks_root)
