"""Read-only: run track_train_seq's occlusion detection + interpolate_segment per camera/segment and report the
segments where interpolate_segment raises (anchor count, duplicate anchor times, anchor-to-anchor rotation steps).
Usage (repo root, in container): python experiments/track_train_data/diag_seg.py SEQ [SEQ ...]"""
import os.path as osp, sys
import joblib, numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import track_train_seq as tts  # noqa: E402

for seq in sys.argv[1:]:
    fp = joblib.load(f'data/behave_train_fresh/fp/{seq}_all.pkl')
    print(f'== {seq}')
    for k in range(fp['fp_poses'].shape[1]):
        P = fp['fp_poses'][:, k]; vis = np.asarray(fp['visibility'][:, k]).reshape(-1); T = len(P)
        R_, t_ = P[:, :3, :3].copy(), P[:, :3, 3].copy()
        segs = tts.merge_close([s for s in tts.find_segments(vis < tts.VIS_THRES) if s[1] - s[0] >= tts.MIN_LEN], tts.MERGE_GAP)
        good = vis >= tts.VIS_THRES
        zero = np.where(vis == 0)[0]
        print(f'  k{k}: {len(segs)} segs, vis==0 frames {len(zero)} {zero[:8].tolist()}')
        for s, e in segs:
            try:
                tts.interpolate_segment(np.arange(T, dtype=np.float64), t_, R_, good, s, e, context=tts.CONTEXT)
            except Exception as ex:
                left, right = tts.grow_anchor_window(good, s, e, tts.CONTEXT, 4) if hasattr(tts, 'grow_anchor_window') else (None, None)
                anc = np.array([i for i in range(left, right) if good[i]])
                rs = Rotation.from_matrix(R_[anc])
                step = (rs[:-1].inv() * rs[1:]).magnitude() * 180 / np.pi
                print(f'    FAIL seg [{s},{e}) len {e - s}: {type(ex).__name__}: {ex} | anchors {len(anc)} window [{left},{right}) '
                      f'| anchor steps deg max {step.max():.2f}, >170: {np.where(step > 170)[0][:5].tolist()} '
                      f'values {step[step > 170][:5].round(3).tolist()} | vis==0 in seg {int((vis[s:e] == 0).sum())}')
