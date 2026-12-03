"""Compare 61-seq eval JSONs: baseline vs track12 vs lossterms (CD + acc/jitter, same as 11/6 Track12 report).
Usage: python experiments/final_eval61_lossterms/compare.py [lossterms_json]  -> prints markdown, writes compare.md"""
import json, sys, glob, os.path as osp
R = 'results'
RUNS = {
    '기준선': f'{R}/selected-views-62seqs+eval_flat-align2gt+20261024-042222.json',
    'Track12': f'{R}/selected-views-62seqs+eval_flat_track12-align2gt+20261106-230333.json',
    '손실항': sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(f'{R}/selected-views-62seqs+eval_flat_lossterms-align2gt+*.json'))[-1],
}
# (key, label, scale, unit, lower_is_better)
ROWS = [('cd_hum', 'CD 사람', 100, 'cm', True), ('cd_obj', 'CD 물체', 100, 'cm', True), ('cd_comb', 'CD 합', 100, 'cm', True),
        ('rot', '물체 회전 오차', None, '°', True), ('transl', '물체 이동 오차', 100, 'cm', True),
        ('v2v', 'v2v', 100, 'cm', True), ('mpjpe', 'MPJPE', 100, 'cm', True),
        ('acc_ot', 'acc 물체 이동', 100, 'cm', True), ('jitter_ot', 'jitter 물체 이동', 100, 'cm', True),
        ('acc_ht', 'acc 사람 이동', 100, 'cm', True), ('acc_hj', 'acc 사람 관절', 100, 'cm', True),
        ('jitter_hj', 'jitter 사람 관절', 100, 'cm', True), ('cont_all', '접촉 정확도', 1, '', False)]
D = {k: json.load(open(p)) for k, p in RUNS.items()}
def rot_deg(d):  # 'rot' key is radians; summary prints degrees
    return float(d['summary'].split('rot=')[1].split(',')[0])
def val(d, key, s):
    return rot_deg(d) if key == 'rot' else d[key] * s
names = list(D)
out = ['| 지표 | ' + ' | '.join(names) + ' | 손실항−기준선 | 손실항−Track12 |', '|---|' + '---|' * (len(names) + 2)]
for key, lab, s, u, low in ROWS:
    v = {n: val(D[n], key, s) for n in names}
    f = (lambda x: f'{x:.3f}') if key in ('cont_all',) else (lambda x: f'{x:.2f}')
    def diff(a, b):
        d = v[a] - v[b]; better = (d < 0) == low and abs(d) > 1e-9
        return f"{d:+.3f}{' ✓' if better else ''}"
    out.append(f'| {lab} ({u}) | ' + ' | '.join(f(v[n]) for n in names) + f" | {diff('손실항', '기준선')} | {diff('손실항', 'Track12')} |")
out += ['', '시퀀스 수: ' + ', '.join(f"{n} {len(D[n]['seqs'])}" for n in names), '파일: ' + ', '.join(f'{n}={osp.basename(p)}' for n, p in RUNS.items())]
md = '\n'.join(out)
open(osp.join(osp.dirname(osp.abspath(__file__)), 'compare.md'), 'w').write(md + '\n')
print(md)
