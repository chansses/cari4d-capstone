"""Read-only diagnosis of track_train_seq.py failures: per camera, visible-frame count and invalid FP rotations.
Usage (repo root, in container): python experiments/track_train_data/diag_fail.py SEQ [SEQ ...]"""
import sys
import joblib
import numpy as np

for seq in sys.argv[1:]:
    fp = joblib.load(f'data/behave_train_fresh/fp/{seq}_all.pkl')
    P, V = fp['fp_poses'], fp['visibility']
    print(f'== {seq}: fp_poses {P.shape}, visibility {V.shape}, frames {len(fp["frames"])} '
          f'({fp["frames"][0]} .. {fp["frames"][-1]})')
    for k in range(P.shape[1]):
        Rk = P[:, k, :3, :3].astype(np.float64)
        v = np.asarray(V[:, k]).reshape(-1)
        det = np.linalg.det(Rk)
        bad = ~np.isfinite(Rk).all((1, 2)) | (np.abs(det - 1) > 1e-3)
        bi = np.where(bad)[0]
        print(f'  k{k}: vis>=0.5 {int((v >= 0.5).sum())}/{len(v)} (vis min {np.nanmin(v):.3f} max {np.nanmax(v):.3f}) | '
              f'invalid R {len(bi)} frames' + (f' idx {bi[:10].tolist()}{"..." if len(bi) > 10 else ""} '
              f'last {bi[-1]} | det {det[bi[:3]].round(4).tolist()} | t {P[bi[0], k, :3, 3].round(3).tolist()} '
              f'| vis there {v[bi[:5]].round(3).tolist()}' if len(bi) else ''))

