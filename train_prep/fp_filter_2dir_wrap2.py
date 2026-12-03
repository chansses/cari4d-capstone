"""fp_filter_2dir_wrap.py + one more case: sequences whose GT starts late.

Problem (Date02_Sub02_monitor_move, 10/8): BEHAVE GT pack and raw masks cover only t0027.000-t0050.233, but the video
starts at t0003. prep/fp_filter_2dir.py cuts the frame range only for sequences in behave_data.const.START_END_FRAMES
(Date03 test sequences only), so it starts at t0003, finds no mask on the first frame and exits ("no mask found").
Fix: if the sequence is not in START_END_FRAMES and its GT pack starts later than t0003.5, add the GT frame range to
START_END_FRAMES (the script's own cutting code then applies). render_fp_nlf only uses FP frames that are in the GT
pack, so nothing downstream changes. Sequences whose GT starts at t0003 are untouched.
Usage: same CLI as prep/fp_filter_2dir.py, from repo root.
"""
import sys, os.path as osp
import joblib
import numpy as np
import estimater as _est
from behave_data.const import START_END_FRAMES

_orig_guess = _est.FoundationPose.guess_translation


def _guess_translation_first_frame_safe(self, depth, mask, K):
    center = _orig_guess(self, depth, mask, K)
    if np.allclose(center, np.zeros(3)) and getattr(self, 'pose_last', None) is None:
        valid = depth >= 0.001
        z = float(np.median(depth[valid])) if valid.any() else 1.0
        H, W = depth.shape[:2]
        center = np.linalg.inv(K) @ np.array([W / 2.0, H / 2.0, 1.0]) * z
        print(f'[wrap] first frame without object depth: provisional center {np.round(center, 3)}')
    return center


_est.FoundationPose.guess_translation = _guess_translation_first_frame_safe


def _add_gt_range():
    if '--video' not in sys.argv:
        return
    seq = osp.basename(sys.argv[sys.argv.index('--video') + 1]).split('.')[0]
    pk = f'data/behave_train_fresh/packed/{seq}_GT-packed.pkl'
    if seq in START_END_FRAMES or not osp.isfile(pk):
        return
    frames = list(joblib.load(pk)['frames'])
    if float(frames[0][1:]) > 3.5:
        START_END_FRAMES[seq] = [frames[0], frames[-1]]
        print(f'[wrap2] {seq}: GT starts late -> FP frame range set to GT range {frames[0]} - {frames[-1]}')


_add_gt_range()
_SCRIPT = 'prep/fp_filter_2dir.py'
exec(compile(open(_SCRIPT).read(), _SCRIPT, 'exec'), globals())
