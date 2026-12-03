"""Scan Track1+2 training FP (data/behave_train_fresh/fp_track12/*_all.pkl) for translation blow-ups vs raw FP.
Per (seq, cam): frames with |t_track - t_raw| > 1 m, max diff, max |t|, contiguous bad ranges and which
track_report segment / hand-attach status they fall in. CPU only."""
import os.path as osp, glob, json, sys
import numpy as np, joblib

ROOT = 'data/behave_train_fresh/fp_track12'
OUT = osp.join(osp.dirname(osp.abspath(__file__)), 'out', 'scan_fp_track12.json')


def ranges(mask):
    idx = np.flatnonzero(mask)
    if len(idx) == 0: return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cuts + 1]]; ends = np.r_[idx[cuts], idx[-1]] + 1
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


res = []
files = sorted(glob.glob(osp.join(ROOT, '*_all.pkl')))
print('n files', len(files), flush=True)
for f in files:
    seq = osp.basename(f).replace('_all.pkl', '')
    d = joblib.load(f)
    P, P0 = np.asarray(d['fp_poses']), np.asarray(d['fp_poses_raw'])
    reps = d.get('track_report', [None] * P.shape[1])
    for k in range(P.shape[1]):
        t, t0 = P[:, k, :3, 3], P0[:, k, :3, 3]
        diff = np.linalg.norm(t - t0, axis=-1)
        nanf = ~np.isfinite(t).all(-1)
        bad = (diff > 1.0) | nanf
        rep = reps[k] if isinstance(reps, (list, tuple)) else (reps.get(k) if isinstance(reps, dict) else None)
        info = []
        for a, b in ranges(bad):
            seg_hit = None
            if rep is not None:
                for s, e in rep.get('segments', []):
                    if a < e and b > s: seg_hit = [int(s), int(e)]
                ha = [str(r[1]) for r in rep.get('hand_attach', []) if seg_hit and list(r[0]) == seg_hit]
                sf = [list(map(int, x[0])) for x in rep.get('spline_failed', [])]
            else:
                ha, sf = None, None
            info.append({'range': [a, b], 'len': b - a, 'max_diff_m': float(np.nanmax(diff[a:b])),
                         'max_abs_t_m': float(np.nanmax(np.abs(t[a:b]))), 'segment': seg_hit, 'attach': ha,
                         'spline_failed': sf, 'frames': [str(d['frames'][a]), str(d['frames'][b - 1])]})
        res.append({'seq': seq, 'cam': k, 'T': int(len(t)), 'n_bad': int(bad.sum()), 'n_nan': int(nanf.sum()),
                    'max_diff_m': float(np.nanmax(diff)), 'p99_diff_m': float(np.nanpercentile(diff, 99)),
                    'bad_ranges': info})
    print(seq, [(r['cam'], r['n_bad'], round(r['max_diff_m'], 2)) for r in res if r['seq'] == seq], flush=True)

json.dump(res, open(OUT, 'w'), indent=1)
bad = [r for r in res if r['n_bad'] > 0]
print(f'\n== {len(bad)} / {len(res)} (seq,cam) with |t_track - t_raw| > 1 m')
for r in sorted(bad, key=lambda r: -r['max_diff_m']):
    print(f"{r['seq']} k{r['cam']} n_bad={r['n_bad']} nan={r['n_nan']} max_diff={r['max_diff_m']:.2f} m")
    for i in r['bad_ranges']:
        print('   ', i)
