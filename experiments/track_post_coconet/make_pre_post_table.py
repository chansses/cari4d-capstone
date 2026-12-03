"""Track->CoCoNet (v4_preCC) vs CoCoNet->Track (postCC) metric tables, read from eval_4way_summary.json
(official eval_normalize align2gt=True + rot smoothness, written by eval_4way.py). No re-evaluation."""
import json
H = 'experiments/track_post_coconet'
d = json.load(open(f'{H}/eval_4way_summary.json'))
ROWS = [('rot', 'rot err (deg)', 1), ('transl', 'transl err (cm)', 100), ('cd_obj', 'CD obj (cm)', 100),
        ('cd_hum', 'CD hum (cm)', 100), ('cd_comb', 'CD comb (cm)', 100), ('acc_ot', 'acc_ot (mm)', 1000),
        ('jitter_ot', 'jitter_ot (mm)', 1000), ('acc_or_deg', 'acc_or (deg)', 1), ('jitter_or_deg', 'jitter_or (deg)', 1)]
out = ['# Track->CoCoNet (preCC) vs CoCoNet->Track (postCC), Step6 results', '',
       'All lower = better. Source: eval_4way_summary.json (eval_normalize align2gt=True).', '']
tables = [('ALL 6 (frame-weighted)', d['all6_frame_weighted'])] + list(d['per_seq'].items())
for name, t in tables:
    out += [f'## {name}', '| metric | baseline | preCC | postCC | preCC-base | postCC-base | better |', '|---|---|---|---|---|---|---|']
    for k, lab, s in ROWS:
        b, pre, post = t['baseline'][k] * s, t['v4_preCC'][k] * s, t['postCC'][k] * s
        out.append(f'| {lab} | {b:.2f} | {pre:.2f} | {post:.2f} | {pre-b:+.2f} | {post-b:+.2f} | {"postCC" if post < pre else "preCC"} |')
    out.append('')
open(f'{H}/pre_vs_post_metrics.md', 'w').write('\n'.join(out))
print('\n'.join(out))
