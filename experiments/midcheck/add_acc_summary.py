"""Add the human/object acceleration + jitter metrics to an existing midcheck summary, without re-running evaluation.
Reads {TAG}_summary.json (written by eval_midcheck.py) and, for each (seq, variant), its 'eval_json' — the full
tools/eval_normalize.py output, which already holds acc_ht/acc_ot/acc_hj/jitter_hj/jitter_ot. Writes
{TAG}_summary_acc.md/.json. ALL 6 = frame-weighted mean (same weighting as eval_midcheck.py).
Translation-type metrics are shown x100 (cm-like, as in the paper tables); acc_or/jitter_or in degrees.
Note: midcheck results are CoCoNet (Step5) output only; paper Table 1 numbers are after Step6.
Usage (repo root): python experiments/midcheck/add_acc_summary.py TAG   (e.g. final31k, mid10k)"""
import json, sys
import numpy as np

HERE = 'experiments/midcheck'
TAG = sys.argv[1]
X100 = ['acc_ot', 'jitter_ot', 'acc_ht', 'acc_hj', 'jitter_hj']
DEG = ['acc_or_deg', 'jitter_or_deg']
KEYS = X100[:2] + DEG + X100[2:]
NAMES = {'acc_ot': 'acc_ot (Acc-o) 물체 이동 가속도 오차', 'jitter_ot': 'jitter_ot 물체 이동 떨림',
         'acc_or_deg': 'acc_or 물체 회전 가속도 오차 (°)', 'jitter_or_deg': 'jitter_or 물체 회전 떨림 (°)',
         'acc_ht': 'acc_ht 사람 이동 가속도 오차', 'acc_hj': 'acc_hj (Acc-h) 사람 관절 가속도 오차',
         'jitter_hj': 'jitter_hj 사람 관절 떨림'}

summ = json.load(open(f'{HERE}/{TAG}_summary.json'))
seqs = list(summ['per_seq'])
variants = list(summ['per_seq'][seqs[0]])
res = {}
for s in seqs:
    res[s] = {}
    for v in variants:
        r = summ['per_seq'][s][v]
        d = json.load(open(r['eval_json']))
        assert d['total'] == r['total'], (s, v, d['total'], r['total'])
        res[s][v] = {k: float(d[k]) * 100 for k in X100}
        res[s][v].update({k: r[k] for k in DEG})
        res[s][v]['total'] = r['total']
allm = {}
for v in variants:
    w = np.array([res[s][v]['total'] for s in seqs], float)
    allm[v] = {k: float(np.sum(np.array([res[s][v][k] for s in seqs]) * w) / w.sum()) for k in KEYS}

a, b = variants
lines = [f'# {TAG}: acceleration / jitter metrics (CoCoNet Step5 output, eval_normalize align2gt)', '',
         'acc_*/jitter_* translation metrics x100 (cm-like, as in paper tables); acc_or/jitter_or in deg; lower is better.',
         'Step5 only (no Step6) -> not comparable to paper Table 1 (after Step6).', '']
for title, table in [('ALL 6 (frame-weighted)', allm)] + [(s, res[s]) for s in seqs]:
    lines += [f'## {title}', f'| metric | {a} | {b} | diff | diff % |', '|---|---|---|---|---|']
    for k in KEYS:
        x, y = table[a][k], table[b][k]
        lines.append(f'| {NAMES[k]} | {x:.3f} | {y:.3f} | {y - x:+.3f} | {(y - x) / x * 100:+.1f}% |')
    lines.append('')
open(f'{HERE}/{TAG}_summary_acc.md', 'w').write('\n'.join(lines))
json.dump({'per_seq': res, 'all': allm}, open(f'{HERE}/{TAG}_summary_acc.json', 'w'), indent=1)
print('\n'.join(lines[:15]))
