"""Run prep/fp_filter_2dir.py unchanged, except for one unhandled case in FoundationPose.register.

Problem (Date04_Sub05_boxlong camera k3, 10/7): on the FIRST frame the object mask has no valid depth, so
estimater.FoundationPose.guess_translation returns (0,0,0) and register() falls back to self.pose_last, which is
still None -> TypeError (estimater.py:268). That camera is excluded from training for all frames
(splits/behave-30fps-exclude.json), but render h5 still needs FP poses for all 4 cameras.
Fix: only when the guess is zero AND there is no previous pose, use a provisional center = image center back-projected
at the median valid scene depth. register() runs on every frame, so later frames recover once the object is visible.
Every other path is the authors' code.

The patch is applied at module level so the per-camera 'spawn' children (which re-import this file as __mp_main__)
get it too; the script body is exec'd in this namespace so its child target pickles as __main__._child_run_kid.
Usage: same CLI as prep/fp_filter_2dir.py, from repo root.
"""
import numpy as np
import estimater as _est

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

_SCRIPT = 'prep/fp_filter_2dir.py'
exec(compile(open(_SCRIPT).read(), _SCRIPT, 'exec'), globals())
