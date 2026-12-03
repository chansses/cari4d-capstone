"""Aggregate verify/{seq}_verify.json (raw vs Track1+2 FP against GT, per camera) over all training sequences.
Each (sequence, camera) counts once. Writes verify_summary.md. Usage: python aggregate_verify.py (from this folder)"""
import glob, json, os.path as osp
from collections import defaultdict
from statistics import mean, median

HERE = osp.dirname(osp.abspath(__file__))
rows = []  # (seq, obj, k, res)
for f in sorted(glob.glob(osp.join(HERE, 'verify', '*_verify.json'))):
    seq = osp.basename(f)[:-len('_verify.json')]
    for k, r in json.load(open(f)).items():
        rows.append((seq, seq.split('_')[2], k, r))

KEYS = [('rot_med', '회전 중앙값(°)'), ('flip90', '90° 초과(%)'), ('rot_sym_med', '대칭 고려 회전(°)'),
        ('trans_med', '이동 중앙값(cm)')]
L = [f'# Track1+2 학습 FP 검증 집계 ({len({r[0] for r in rows})}개 시퀀스 × 카메라 = {len(rows)}개)', '',
     '각 (시퀀스, 카메라)의 값(구간 내 중앙값/비율)을 평균·중앙값으로 묶음. 낮을수록 좋음.', '']
for part, title in [('all', '전체 프레임'), ('nonocc', '비가림 구간 (Track1)'), ('occ', '가림 구간 (Track2)')]:
    sub = [r for r in rows if part in r[3]['raw']]
    L += [f'## {title} (n={len(sub)})', '| 지표 | 원본 평균 | Track 평균 | 원본 중앙값 | Track 중앙값 |', '|---|---|---|---|---|']
    for key, name in KEYS:
        a = [r[3]['raw'][part][key] for r in sub]; b = [r[3]['track'][part][key] for r in sub]
        L.append(f'| {name} | {mean(a):.2f} | {mean(b):.2f} | {median(a):.2f} | {median(b):.2f} |')
    if part == 'all':
        for key, name in [('acc_or', '회전 가속 acc_or(°)'), ('jitter_or', '회전 떨림 jitter_or(°)')]:
            a = [r[3]['raw'][part][key] for r in sub]; b = [r[3]['track'][part][key] for r in sub]
            L.append(f'| {name} | {mean(a):.2f} | {mean(b):.2f} | {median(a):.2f} | {median(b):.2f} |')
    if part != 'all':
        worse = sum(r[3]['track'][part]['rot_med'] > r[3]['raw'][part]['rot_med'] + 1 for r in sub)
        better = sum(r[3]['track'][part]['rot_med'] < r[3]['raw'][part]['rot_med'] - 1 for r in sub)
        L.append(f'\n회전 중앙값이 1° 넘게 나빠진 카메라 {worse}/{len(sub)}, 1° 넘게 좋아진 카메라 {better}/{len(sub)}')
    L.append('')

L += ['## 물체별 (가림 구간 회전 중앙값, 비가림 구간 이동 중앙값; 카메라 평균)',
      '| 물체 | 카메라 수 | 가림 rot 원본 | 가림 rot Track | 비가림 trans 원본 | 비가림 trans Track | acc_or 원본 | acc_or Track |',
      '|---|---|---|---|---|---|---|---|']
by = defaultdict(list)
for r in rows:
    by[r[1]].append(r[3])
for obj in sorted(by):
    rs = by[obj]
    occ = [x for x in rs if 'occ' in x['raw']]; non = [x for x in rs if 'nonocc' in x['raw']]
    f = lambda xs, n, p, k: f'{mean(x[n][p][k] for x in xs):.1f}' if xs else '-'
    L.append(f'| {obj} | {len(rs)} | {f(occ, "raw", "occ", "rot_med")} | {f(occ, "track", "occ", "rot_med")} | '
             f'{f(non, "raw", "nonocc", "trans_med")} | {f(non, "track", "nonocc", "trans_med")} | '
             f'{f(rs, "raw", "all", "acc_or")} | {f(rs, "track", "all", "acc_or")} |')
open(osp.join(HERE, 'verify_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
