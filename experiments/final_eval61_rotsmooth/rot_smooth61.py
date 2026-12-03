"""acc_or_deg / jitter_or_deg for the 61 Date03 Step6 outputs: baseline (final_eval61/eval_flat) vs
Track1+2 retrain (final_eval61_track12/eval_flat_track12). Run from the repo root inside the container.
Per-seq values come from experiments/track_post_coconet/eval_4way.py rot_smoothness() unchanged
(pr cut to len(gt frames)); the 61-seq mean is frame-weighted, as in eval_4way.py."""
import json, os, os.path as osp, sys
import numpy as np
sys.path.insert(0, 'experiments/track_post_coconet')
from eval_4way import rot_smoothness  # noqa: E402
import torch  # noqa: E402

FLATS = {'baseline': 'experiments/final_eval61/eval_flat',
         'track12': 'experiments/final_eval61_track12/eval_flat_track12',
         'lossterms': 'experiments/final_eval61_lossterms/eval_flat_lossterms'}
SEQS = open('experiments/final_eval61/seqs61.txt').read().split()
OUT = 'experiments/final_eval61_rotsmooth/out'

res = {}
for seq in SEQS:
    n = len(torch.load(f'output/gt/{seq}.pth', map_location='cpu', weights_only=False)['gt']['frames'])
    res[seq] = {'n': n}
    for v, flat in FLATS.items():
        a, j = rot_smoothness(f'{flat}/{seq}.pth', seq)
        res[seq][v] = {'acc_or_deg': a, 'jitter_or_deg': j}
    print(f"{seq:34s} n={n:5d} " + ' '.join(f"{v}: acc_or={res[seq][v]['acc_or_deg']:7.2f} jitter_or={res[seq][v]['jitter_or_deg']:7.2f}"
                                          for v in FLATS), flush=True)

w = np.array([res[s]['n'] for s in SEQS], float)
allm = {v: {k: float(np.sum(np.array([res[s][v][k] for s in SEQS]) * w) / w.sum()) for k in ['acc_or_deg', 'jitter_or_deg']}
        for v in FLATS}
json.dump({'per_seq': res, 'all61_frame_weighted': allm, 'total_frames': int(w.sum())},
          open(f'{OUT}/rot_smooth61.json', 'w'), indent=1)
lines = ['# 61 Date03 seqs, Step6, rotation smoothness (deg, lower is better, frame-weighted)', '',
         f'total frames {int(w.sum())}', '', '| metric | ' + ' | '.join(FLATS) + ' | track12-baseline | lossterms-baseline |',
         '|---|' + '---|' * (len(FLATS) + 2)]
for k in ['acc_or_deg', 'jitter_or_deg']:
    b = allm['baseline'][k]
    dd = ' | '.join(f"{allm[v][k]-b:+.3f} ({(allm[v][k]-b)/b*100:+.1f}%)" for v in ['track12', 'lossterms'])
    lines.append(f'| {k} | ' + ' | '.join(f'{allm[v][k]:.3f}' for v in FLATS) + f' | {dd} |')
lines.append('')
for v in ['track12', 'lossterms']:
    c = {k: sum(res[s][v][k] < res[s]['baseline'][k] for s in SEQS) for k in ['acc_or_deg', 'jitter_or_deg']}
    lines.append(f'seqs where {v} < baseline: acc_or {c["acc_or_deg"]}/61, jitter_or {c["jitter_or_deg"]}/61')
open(f'{OUT}/rot_smooth61.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
