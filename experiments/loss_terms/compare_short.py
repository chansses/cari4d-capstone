"""Compare the short loss-terms run (job 122192) with baseline / track12 over the same opt-step range. CPU, log-only.
Reuses the parser of experiments/loss_spike_analysis/analyze_loss_spikes.py (load_run, RUNS, COMPS).
Baseline log only covers opt step >= 400 (earlier logs lost); track12 covers 0.. but has its own FP-data t-spikes.
"""
import sys, os, os.path as osp, re, json
sys.path.append(osp.join(os.getcwd(), 'experiments', 'loss_spike_analysis'))
import numpy as np, pandas as pd
from analyze_loss_spikes import load_run, RUNS, COMPS, NUM

SHORT = '/ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/logs/train_122192.raw.log'
OUT = '/ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/out'
os.makedirs(OUT, exist_ok=True)
RE_EXT = re.compile(r'ext step (\d+) rvelo: ' + NUM + ', tvelo: ' + NUM + ', hoi: ' + NUM + ', hoi_v: ' + NUM +
                    ', base: ' + NUM + ', tot_ext: ' + NUM)
RE_EVAL = re.compile(r'--- Eval at step (\d+), loss: ' + NUM)

runs = {'short_ext': [SHORT], 'baseline': RUNS['baseline'], 'track12': RUNS['track12']}
dfs = {}
for k, files in runs.items():
    out = load_run(files)
    dfs[k] = out[0] if isinstance(out, tuple) else out
smax = int(dfs['short_ext'].index.max())
print('short run max opt step', smax)

# ext lines (train + eval lines mixed; eval lines are dropped like analyze_loss_spikes: lines of step s before eval)
ext = {}
with open(SHORT, errors='replace') as f:
    for raw in f:
        for m in RE_EXT.finditer(raw):
            ext.setdefault(int(m.group(1)), []).append([float(x) for x in m.groups()[1:]])
        for m in RE_EVAL.finditer(raw):
            ext[int(m.group(1))] = []
E = pd.DataFrame([[s] + list(np.mean(v, 0)) for s, v in sorted(ext.items()) if v],
                 columns=['step', 'rvelo', 'tvelo', 'hoi', 'hoi_v', 'base', 'tot_ext']).set_index('step')

wins = [(0, 200), (200, 400), (400, smax + 1)]
rows = []
for name, df in dfs.items():
    for a, b in wins:
        d = df[(df.index >= a) & (df.index < b)]
        if len(d) == 0:
            continue
        r = {'run': name, 'win': f'{a}-{b - 1}', 'n_steps': len(d), 'n_nan': int(d['n_nan'].sum()),
             'zero_line_frac': float(d['n_zero'].sum() / d['n_lines'].sum())}
        for c in ['tot', 'r', 't', 'r_abs', 'hum_r', 'hum_t', 'hum_j', 'hum_b', 'contact']:
            r[c + '_med'] = float(d[c].median())
        r['tot_mean'] = float(d['tot'].mean())
        r['tot_max_line'] = float(d['tot_max_line'].max())
        r['t_max_line'] = None
        rows.append(r)
T = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('\n== base loss components, median of per-opt-step means')
print(T.round(4).to_string(index=False))

# spikes: per-step tot > 2x rolling median(51) within the short range
print('\n== spikes (per-step mean tot > 2x / 10x rolling median, steps <= %d)' % smax)
for name, df in dfs.items():
    d = df[df.index <= smax]['tot']
    if len(d) < 60:
        continue
    med = d.rolling(51, center=True, min_periods=10).median()
    ratio = d / (med + 1e-8)
    print(f"{name}: n={len(d)}  >2x: {int((ratio > 2).sum())}  >10x: {int((ratio > 10).sum())}  max ratio {ratio.max():.2f} at step {int(ratio.idxmax())}")

print('\n== ext terms (weighted) of short run, median per window; ratio to base')
for a, b in wins:
    d = E[(E.index >= a) & (E.index < b)]
    print(f'{a}-{b - 1}: n={len(d)} ' + ', '.join(f'{c}={d[c].median():.4f}' for c in E.columns)
          + f"  extra/base={(d[['rvelo', 'tvelo', 'hoi', 'hoi_v']].sum(1) / (d['base'] + 1e-8)).median():.3f}")
print('ext finite:', bool(np.isfinite(E.values).all()))

T.to_csv(osp.join(OUT, 'compare_short_windows.csv'), index=False)
E.to_csv(osp.join(OUT, 'short_ext_per_step.csv'))
for name, df in dfs.items():
    df[df.index <= smax].to_csv(osp.join(OUT, f'per_step_{name}_0-{smax}.csv'))
print('saved to', OUT)
