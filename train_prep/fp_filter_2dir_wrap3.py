"""fp_filter_2dir_wrap2.py + one more case: sequences whose GT/masks END before the video does.

Problem (Date04_Sub05_monitor, 10/9, job 111629_0): raw masks and GT stop at t0054.000 while the video goes on.
FP jumped forward to the last masked frame, then load_rgbmd() got None for t0054.033 (load_masks returns None when
the key is missing) and cv2.resize crashed. Fix: for every sequence not already in START_END_FRAMES, put the GT
range into START_END_FRAMES -- start = GT first frame only if GT starts late (wrap2 behaviour, else t0000.000 =
no cut at the start), end = GT last frame. fp_filter_2dir.py's own cutting (line 73-81) then trims both ends.
Frames after the GT end have no mask and render_fp_nlf only uses GT frames, so nothing downstream changes; for
sequences whose video ends at or before the GT end the cut is a no-op.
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
    start = frames[0] if float(frames[0][1:]) > 3.5 else 't0000.000'
    START_END_FRAMES[seq] = [start, frames[-1]]
    print(f'[wrap3] {seq}: GT {frames[0]} - {frames[-1]} -> FP frame range {start} - {frames[-1]}')


_add_gt_range()
_SCRIPT = 'prep/fp_filter_2dir.py'
exec(compile(open(_SCRIPT).read(), _SCRIPT, 'exec'), globals())
