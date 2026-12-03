"""Loss spike analysis for CoCoNet training runs (log-only, CPU).

Parses the per-micro-batch loss lines printed by learning/training/trainer.py:518
  "step N hum_r:.., hum_t:.., hum_j: .., hum_b: .., velo: .., r_abs:.., t_abs:.., r: .., t: .., contact: .., tot: .."
(4 ranks x grad_accum 2 = 8 lines per optimizer step). Validation batches use the same forward_step and print the
same line with the current step, followed by "--- Eval at step N, ..." (trainer.py:263) -> those lines are dropped.

Outputs (out/): per_step_<run>.csv, summary.json, summary.md, fig_*.png
"""
import re, os, os.path as osp, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOGS_BASE = '/ceph_data/chanse0727/slurm_logs/train_prep/train_full/logs'
LOGS_T12 = '/ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs'
RUNS = {
    # order matters: later files override earlier ones for overlapping steps (resumes restart from last ckpt)
    'baseline': [f'{LOGS_BASE}/{f}' for f in [
        'train_v2_112676.raw.log', 'train_v2_112677.raw.log', 'train_v3_112694.raw.log', 'train_v3_112695.raw.log',
        'train_v4_112827.raw.log', 'train_v4_112828.raw.log', 'train_v5_112969.raw.log',
        'train_v6_112990.raw.log', 'train_v6_113556.raw.log']],
    'track12': [f'{LOGS_T12}/train_118190.raw.log'],
}
COMPS = ['hum_r', 'hum_t', 'hum_j', 'hum_b', 'velo', 'r_abs', 't_abs', 'r', 't', 'contact', 'tot']
NUM = r'(nan|-?inf|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)'  # strict: prints from several ranks can be glued ("1.671step 12 ...")
RE_STEP = re.compile(r'step (\d+) hum_r:' + NUM + r', hum_t:' + NUM + r', hum_j: ' + NUM + r', hum_b: ' + NUM +
                     r', velo: ' + NUM + r', r_abs:' + NUM + r', t_abs:' + NUM + r', r: ' + NUM + r', t: ' + NUM +
                     r', contact: ' + NUM + r', tot: ' + NUM)
RE_EVAL = re.compile(r'--- Eval at step (\d+), loss: ' + NUM)
OUT = osp.join(osp.dirname(osp.abspath(__file__)), 'out')


def parse_file(path):
    """Return dict step -> list of train line arrays, and list of (step, eval_loss)."""
    lines_by_step, evals = {}, []
    with open(path, errors='replace') as f:
        for raw in f:
            for m in RE_STEP.finditer(raw):  # tqdm '\r' may glue several prints on one physical line
                s = int(m.group(1))
                lines_by_step.setdefault(s, []).append(np.array([float(x) for x in m.groups()[1:]]))
            for m in RE_EVAL.finditer(raw):
                s = int(m.group(1))
                evals.append((s, float(m.group(2))))
                # everything printed for step s before the (latest) eval line is validation -> drop it
                lines_by_step[s] = []
    return lines_by_step, evals


def load_run(files):
    merged, evals_all = {}, {}
    for p in files:
        if not osp.exists(p):
            print('missing', p); continue
        lbs, ev = parse_file(p)
        for s, v in lbs.items():
            if len(v) > 0:
                merged[s] = v  # later file overrides
        for s, l in ev:
            evals_all.setdefault(s, {})[p] = evals_all.get(s, {}).get(p, []) + [l]
        print(f'{osp.basename(p)}: steps {min(lbs) if lbs else None}-{max(lbs) if lbs else None}, n={len(lbs)}', flush=True)
    rows, line_rows = [], []
    for s in sorted(merged):
        arr = np.stack(merged[s])  # (n_lines, 11)
        nz = arr[:, -1] > 0
        row = {'step': s, 'n_lines': len(arr), 'n_zero': int((~nz).sum()), 'n_nan': int(np.isnan(arr).any(1).sum())}
        for i, c in enumerate(COMPS):
            row[c] = float(np.nanmean(arr[:, i]))
        row['r_max_line'] = float(np.nanmax(arr[:, COMPS.index('r')]))
        row['tot_max_line'] = float(np.nanmax(arr[:, -1]))
        rows.append(row)
        for a in arr:
            line_rows.append([s] + list(a))
    df = pd.DataFrame(rows).set_index('step')
    dl = pd.DataFrame(line_rows, columns=['step'] + COMPS)
    ev = []
    for s in sorted(evals_all):
        last_file = list(evals_all[s].keys())[-1]
        ev.append((s, float(np.mean(evals_all[s][last_file])), len(evals_all[s][last_file])))
    de = pd.DataFrame(ev, columns=['step', 'eval_loss', 'n_ranks']).set_index('step')
    return df, dl, de


def rolling(x, w, fn='median'):
    r = x.rolling(w, center=True, min_periods=max(5, w // 5))
    return getattr(r, fn)()


def analyze(name, df):
    S = df['tot']
    med = rolling(S, 501)
    mad = rolling((S - med).abs(), 501)
    sig = 1.4826 * mad
    spike = S > med + 5 * sig
    sm = rolling(S, 100, 'mean')
    trend = rolling(S, 2001)
    bump = (sm / trend) > 1.15
    # contiguous bump segments >= 20 steps
    segs = []
    steps = df.index.values
    cur = None
    for s, b in zip(steps, bump.values):
        if b and cur is None: cur = [s, s]
        elif b: cur[1] = s
        elif cur is not None:
            if cur[1] - cur[0] >= 20: segs.append(tuple(cur))
            cur = None
    if cur is not None and cur[1] - cur[0] >= 20: segs.append(tuple(cur))

    comp_med = {c: rolling(df[c], 501) for c in COMPS if c != 'tot'}

    def attribution(sel):
        ex = {c: float((df.loc[sel, c] - comp_med[c].loc[sel]).mean()) for c in comp_med}
        pos = sum(max(v, 0) for v in ex.values()) + 1e-12
        return {c: round(v, 4) for c, v in ex.items()}, {c: round(max(v, 0) / pos, 3) for c, v in ex.items()}

    spikes = []
    for s in df.index[spike.fillna(False)]:
        ex, share = attribution([s])
        pre = S.loc[s - 50:s - 1].mean(); post = S.loc[s + 1:s + 50].mean()
        spikes.append({'step': int(s), 'tot': round(float(S[s]), 3), 'median': round(float(med[s]), 3),
                       'ratio': round(float(S[s] / med[s]), 2), 'top_comp': max(share, key=share.get),
                       'share': share, 'r_max_line': round(float(df.loc[s, 'r_max_line']), 3),
                       'n_zero': int(df.loc[s, 'n_zero']), 'post50/pre50': round(float(post / pre), 3)})
    seg_info = []
    for a, b in segs:
        sel = df.loc[a:b].index
        ex, share = attribution(sel)
        pk = sm.loc[a:b].idxmax()
        pre = S.loc[a - 300:a - 1].mean(); post = S.loc[b + 1:b + 300].mean()
        n_sp = int(spike.loc[a:b].sum())
        seg_info.append({'start': int(a), 'end': int(b), 'len': int(b - a + 1), 'peak_step': int(pk),
                         'peak_smooth': round(float(sm[pk]), 3), 'trend_at_peak': round(float(trend[pk]), 3),
                         'peak_ratio': round(float(sm[pk] / trend[pk]), 3), 'n_spikes_inside': n_sp,
                         'top_comp': max(share, key=share.get), 'share': share, 'excess': ex,
                         'post300/pre300': round(float(post / pre), 3)})
    return dict(med=med, sig=sig, spike=spike, sm=sm, trend=trend, spikes=spikes, segs=seg_info)


def main():
    os.makedirs(OUT, exist_ok=True)
    data, res, summary = {}, {}, {}
    for name, files in RUNS.items():
        df, dl, de = load_run(files)
        df.to_csv(osp.join(OUT, f'per_step_{name}.csv'))
        de.to_csv(osp.join(OUT, f'eval_{name}.csv'))
        data[name] = (df, dl, de)
        res[name] = analyze(name, df)
        r = res[name]
        hr = dl['hum_r']
        summary[name] = {
            'steps': [int(df.index.min()), int(df.index.max())], 'n_steps': int(len(df)),
            'missing_steps': int(df.index.max() - df.index.min() + 1 - len(df)),
            'lines_per_step_counts': {int(k): int(v) for k, v in df['n_lines'].value_counts().items()},
            'frac_zero_lines': round(float((dl['tot'] == 0).mean()), 4),
            'n_nan_lines': int(df['n_nan'].sum()),
            'hum_r_line_hist': {f'{a:.2f}-{a + 0.05:.2f}': int(((hr >= a) & (hr < a + 0.05)).sum())
                                for a in np.arange(0, 0.6, 0.05)},
            'tot_mean_by_quarter': [round(float(x), 3) for x in
                                    [df['tot'].iloc[i * len(df) // 4:(i + 1) * len(df) // 4].mean() for i in range(4)]],
            'r_share_of_tot_mean': round(float(df['r'].mean() / df['tot'].mean()), 3),
            'line_r_quantiles': {q: round(float(dl.loc[dl.tot > 0, 'r'].quantile(q)), 3) for q in [0.5, 0.9, 0.99, 0.999]},
            'line_tot_quantiles': {q: round(float(dl.loc[dl.tot > 0, 'tot'].quantile(q)), 3) for q in [0.5, 0.9, 0.99, 0.999]},
            'n_spikes': len(r['spikes']), 'spike_top_comp_counts': pd.Series([s['top_comp'] for s in r['spikes']]).value_counts().to_dict(),
            'spike_post50_pre50_median': round(float(np.median([s['post50/pre50'] for s in r['spikes']])), 3) if r['spikes'] else None,
            'segments': r['segs'],
            'top20_spikes': sorted(r['spikes'], key=lambda s: -s['ratio'])[:20],
            'eval_first_last': [[int(de.index[0]), round(float(de.iloc[0, 0]), 3)], [int(de.index[-1]), round(float(de.iloc[-1, 0]), 3)]] if len(de) else None,
        }
    # cross-run comparison
    a, b = data['baseline'][0]['tot'], data['track12'][0]['tot']
    common = a.index.intersection(b.index)
    sa, sb = res['baseline']['spike'].reindex(common).fillna(False), res['track12']['spike'].reindex(common).fillna(False)
    resid_a = (a - res['baseline']['med']).reindex(common); resid_b = (b - res['track12']['med']).reindex(common)
    summary['cross'] = {'n_common_steps': int(len(common)),
                        'corr_tot_residual': round(float(np.corrcoef(resid_a.fillna(0), resid_b.fillna(0))[0, 1]), 4),
                        'corr_smooth100': round(float(np.corrcoef(res['baseline']['sm'].reindex(common).fillna(0),
                                                                    res['track12']['sm'].reindex(common).fillna(0))[0, 1]), 4),
                        'spikes_same_step': int((sa & sb).sum()),
                        'expected_by_chance': round(float(sa.mean() * sb.mean() * len(common)), 2)}
    json.dump(summary, open(osp.join(OUT, 'summary.json'), 'w'), indent=1, default=str)

    # ---- figures
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    for ax, name in zip(axes, RUNS):
        df = data[name][0]; r = res[name]
        ax.plot(df.index, df['tot'], lw=0.3, alpha=0.35, color='gray', label='per-step mean tot (8 micro-batches)')
        ax.plot(df.index, r['sm'], lw=1.2, color='C0', label='rolling mean 100')
        ax.plot(df.index, r['trend'], lw=1.0, color='k', ls='--', label='rolling median 2001')
        sp = df.index[r['spike'].fillna(False)]
        ax.scatter(sp, df.loc[sp, 'tot'], s=10, color='red', zorder=3, label=f'spikes (>med+5σ) n={len(sp)}')
        for sg in r['segs']:
            ax.axvspan(sg['start'], sg['end'], color='orange', alpha=0.25)
        ax.set_yscale('log'); ax.set_title(f'{name}: training loss (orange = bump segments, smooth/trend>1.15)')
        ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.3)
    axes[-1].set_xlabel('optimizer step')
    fig.tight_layout(); fig.savefig(osp.join(OUT, 'fig_loss_spikes.png'), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    for ax, name in zip(axes, RUNS):
        df = data[name][0]
        for c in ['r', 't', 'r_abs', 'hum_r', 'hum_t', 'hum_j', 'hum_b', 'contact']:
            ax.plot(df.index, rolling(df[c], 100, 'mean'), lw=1, label=c)
        ax.set_yscale('log'); ax.set_title(f'{name}: loss components (rolling mean 100)'); ax.legend(fontsize=8, ncol=4); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(osp.join(OUT, 'fig_components.png'), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for name in RUNS:
        dl = data[name][1]
        axes[0].hist(dl['hum_r'], bins=120, range=(0, 0.6), histtype='step', label=name)
        axes[1].hist(dl.loc[dl.tot > 0, 'r'], bins=200, range=(0, 6), histtype='step', label=name, log=True)
        de = data[name][2]
        axes[2].plot(de.index, de['eval_loss'], marker='.', lw=0.8, label=name)
    axes[0].set_title('hum_r per micro-batch line (mask fraction proxy)'); axes[1].set_title('r per line (non-zero lines, log)')
    axes[2].set_title('eval loss (mean over ranks)')
    for ax in axes: ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(osp.join(OUT, 'fig_hist_eval.png'), dpi=110); plt.close(fig)

    # zoom on the 6 largest segments/spikes of track12
    name = 'track12'; df = data[name][0]; r = res[name]
    centers = [s['peak_step'] for s in sorted(r['segs'], key=lambda s: -s['peak_ratio'])[:3]] + \
              [s['step'] for s in sorted(r['spikes'], key=lambda s: -s['ratio'])[:3]]
    if centers:
        fig, axes = plt.subplots(len(centers), 1, figsize=(14, 3 * len(centers)))
        axes = np.atleast_1d(axes)
        for ax, c in zip(axes, centers):
            w = df.loc[c - 300:c + 300]
            for comp in ['tot', 'r', 't', 'r_abs', 'hum_j', 'hum_r']:
                ax.plot(w.index, w[comp], lw=0.8, label=comp)
            ax.axvline(c, color='r', ls=':'); ax.set_yscale('log'); ax.set_title(f'{name} around step {c}'); ax.legend(fontsize=7, ncol=6)
        fig.tight_layout(); fig.savefig(osp.join(OUT, 'fig_zoom_track12.png'), dpi=100); plt.close(fig)

    # ---- markdown
    md = ['# Loss spike analysis (log-only)\n']
    for name in RUNS:
        s = summary[name]
        md.append(f'## {name}\n')
        md.append(f"- steps {s['steps']} (n={s['n_steps']}, missing {s['missing_steps']}), lines/step {s['lines_per_step_counts']}")
        md.append(f"- zero lines {s['frac_zero_lines']*100:.2f}%, nan lines {s['n_nan_lines']}")
        md.append(f"- tot mean by quarter {s['tot_mean_by_quarter']}, r share of tot {s['r_share_of_tot_mean']}")
        md.append(f"- line r quantiles {s['line_r_quantiles']}, line tot quantiles {s['line_tot_quantiles']}")
        md.append(f"- hum_r line hist {s['hum_r_line_hist']}")
        md.append(f"- spikes {s['n_spikes']}, top comp counts {s['spike_top_comp_counts']}, median post50/pre50 {s['spike_post50_pre50_median']}")
        md.append(f"- eval first/last {s['eval_first_last']}\n")
        md.append('| seg start | end | len | peak step | smooth | trend | ratio | spikes in | top comp | r share | post/pre300 |')
        md.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for g in s['segments']:
            md.append(f"| {g['start']} | {g['end']} | {g['len']} | {g['peak_step']} | {g['peak_smooth']} | {g['trend_at_peak']} | "
                      f"{g['peak_ratio']} | {g['n_spikes_inside']} | {g['top_comp']} | {g['share'].get('r')} | {g['post300/pre300']} |")
        md.append('\n| spike step | tot | median | ratio | top comp | r_max_line | n_zero | post50/pre50 |')
        md.append('|---|---|---|---|---|---|---|---|')
        for p in s['top20_spikes']:
            md.append(f"| {p['step']} | {p['tot']} | {p['median']} | {p['ratio']} | {p['top_comp']} | {p['r_max_line']} | {p['n_zero']} | {p['post50/pre50']} |")
        md.append('')
    md.append(f"## cross-run\n{summary['cross']}\n")
    open(osp.join(OUT, 'summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
