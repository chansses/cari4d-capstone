"""Full-run log comparison: baseline vs track12 vs lossterms (CPU, log only).
Eval loss printed by lossterms run includes the extra terms (ExtTrainer.forward_step is used in eval_model),
so base-only eval is recomputed from the per-batch base lines printed for step s right before '--- Eval at step s'.
"""
import sys, re, os.path as osp, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'loss_spike_analysis'))
import analyze_loss_spikes as A

HERE = osp.dirname(osp.abspath(__file__)); OUT = osp.join(HERE, 'out')
LT = osp.join(HERE, 'full/logs/train_123111.raw.log')
RUNS = {'baseline': A.RUNS['baseline'], 'track12': A.RUNS['track12'], 'lossterms': [LT]}
RE_EXT = re.compile(r'ext step (\d+) rvelo: ' + A.NUM + ', tvelo: ' + A.NUM + ', hoi: ' + A.NUM + ', hoi_v: ' + A.NUM
                    + ', base: ' + A.NUM + ', tot_ext: ' + A.NUM)

def eval_base(path):
    """step -> (mean base tot over val lines, mean ext-included, n lines)."""
    cur, ext, res = {}, {}, {}
    with open(path, errors='replace') as f:
        for raw in f:
            for m in A.RE_STEP.finditer(raw):
                cur.setdefault(int(m.group(1)), []).append(float(m.group(12)))
            for m in RE_EXT.finditer(raw):
                ext.setdefault(int(m.group(1)), []).append([float(x) for x in m.groups()[1:]])
            for m in A.RE_EVAL.finditer(raw):
                s = int(m.group(1))
                if s not in res:
                    res[s] = (cur.get(s, []), ext.get(s, []))
                cur[s] = []; ext[s] = []
    return res

def ext_train(path):
    d = {}
    with open(path, errors='replace') as f:
        for raw in f:
            for m in RE_EXT.finditer(raw):
                d.setdefault(int(m.group(1)), []).append([float(x) for x in m.groups()[1:]])
    rows = [[s] + list(np.mean(v, 0)) for s, v in sorted(d.items())]
    return pd.DataFrame(rows, columns=['step', 'rvelo', 'tvelo', 'hoi', 'hoi_v', 'base', 'tot_ext']).set_index('step')

def main():
    dfs, evs = {}, {}
    for k, files in RUNS.items():
        df, _, de = A.load_run(files); dfs[k] = df; evs[k] = de
    md = ['# 손실항 본 학습 로그 비교 (기준선 / Track12 / 손실항)', '']
    comps = ['tot', 'r', 't', 'r_abs', 't_abs', 'hum_j', 'hum_r', 'hum_t', 'velo', 'contact']
    wins = [(0, 2000), (10000, 12000), (20000, 22000), (29000, 31250)]
    md.append('## 학습 base 항목 구간별 중앙값 (tot=0 줄 제외 전, step 평균의 중앙값)')
    for lo, hi in wins:
        md += ['', f'### step {lo}-{hi}', '| 항목 | ' + ' | '.join(dfs) + ' |', '|---|' + '---|' * len(dfs)]
        for c in comps:
            md.append(f'| {c} | ' + ' | '.join(f"{d.loc[(d.index>=lo)&(d.index<hi), c].median():.4f}" for d in dfs.values()) + ' |')
    # eval
    eb = eval_base(LT)
    rows = []
    for s, (b, e) in sorted(eb.items()):
        rows.append({'step': s, 'lt_base_eval': np.mean(b) if b else np.nan, 'n': len(b),
                     'lt_ext_eval': np.mean([x[-1] for x in e]) if e else np.nan,
                     **{f'lt_{n}': (np.mean([x[i] for x in e]) if e else np.nan) for i, n in enumerate(['rvelo', 'tvelo', 'hoi', 'hoi_v'])}})
    le = pd.DataFrame(rows).set_index('step')
    ev = pd.DataFrame({'baseline': evs['baseline']['eval_loss'], 'track12': evs['track12']['eval_loss'],
                       'lossterms_printed': evs['lossterms']['eval_loss']}).join(le, how='outer')
    ev.to_csv(osp.join(OUT, 'compare_full_eval.csv'))
    md += ['', '## eval loss (lossterms는 base만 다시 계산: lt_base_eval)', '',
           '| step | baseline | track12 | lossterms 출력값(추가항 포함) | lossterms base만 | n줄 | rvelo | tvelo | hoi | hoi_v |', '|---|---|---|---|---|---|---|---|---|---|']
    for s in [500, 1000, 2500, 5000, 10000, 15000, 20000, 25000, 28000, 30000, 31000, 31219]:
        if s in ev.index:
            r = ev.loc[s]
            md.append(f"| {s} | {r.baseline:.4f} | {r.track12:.4f} | {r.lossterms_printed:.4f} | {r.lt_base_eval:.4f} | {int(r.n) if r.n==r.n else 0} | "
                      f"{r.lt_rvelo:.4f} | {r.lt_tvelo:.4f} | {r.lt_hoi:.4f} | {r.lt_hoi_v:.4f} |")
    last = ev[ev.index >= 28000]
    md += ['', f"eval step>=28000 평균: baseline {last.baseline.mean():.4f}, track12 {last.track12.mean():.4f}, "
           f"lossterms base {last.lt_base_eval.mean():.4f}, lossterms 출력 {last.lossterms_printed.mean():.4f}"]
    et = ext_train(LT); et.to_csv(osp.join(OUT, 'compare_full_ext_train.csv'))
    md += ['', '## 추가 손실항 학습 중 변화 (가중치 곱한 값, 구간 중앙값)', '| 구간 | rvelo | tvelo | hoi | hoi_v | base |', '|---|---|---|---|---|---|']
    for lo, hi in wins:
        w = et[(et.index >= lo) & (et.index < hi)]
        md.append(f'| {lo}-{hi} | ' + ' | '.join(f'{w[c].median():.4f}' for c in ['rvelo', 'tvelo', 'hoi', 'hoi_v', 'base']) + ' |')
    # spikes
    md += ['', '## 큰 spike (step 평균 tot > 501-step 이동중앙값의 3배)']
    for k, d in dfs.items():
        med = d['tot'].rolling(501, center=True, min_periods=50).median()
        md.append(f'- {k}: {(d["tot"] > 3 * med).sum()}개, 최대비 {(d["tot"] / med).max():.1f}배')
    open(osp.join(OUT, 'compare_full.md'), 'w').write('\n'.join(md) + '\n')
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for k, d in dfs.items():
        for i, c in enumerate(['tot', 'r', 't']):
            ax[i].plot(d[c].rolling(500, min_periods=50).median(), label=k)
            ax[i].set_title(f'train {c} (500-step rolling median)'); ax[i].set_yscale('log')
    ax[0].legend(); fig.tight_layout(); fig.savefig(osp.join(OUT, 'compare_full_train.png'), dpi=110)
    fig, a = plt.subplots(figsize=(8, 4.5))
    for c in ['baseline', 'track12', 'lt_base_eval', 'lossterms_printed']:
        s = ev[c].dropna(); a.plot(s.index, s.values, label=c)
    a.set_yscale('log'); a.legend(); a.set_title('eval loss'); fig.tight_layout(); fig.savefig(osp.join(OUT, 'compare_full_eval.png'), dpi=110)
    print('\n'.join(md))

if __name__ == '__main__':
    main()
