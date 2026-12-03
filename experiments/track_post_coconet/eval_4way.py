"""4-way Step6 comparison on the 6 Date03 sequences (run from the repo root inside the container).

  baseline : FP -> CoCoNet -> Step6
  v4_noCC  : FP -> Track1+2 -> Step6               (experiments/track1_track2_reproduction, CoCoNet skipped)
  v4_preCC : FP -> Track1+2 -> CoCoNet -> Step6    (out_step6_v4_withCoCoNet)
  postCC   : FP -> CoCoNet -> Track1+2 -> Step6    (this experiment, out_step6)

Metrics: the official tools/eval_normalize.py (align2gt=True), run unchanged as a subprocess once per
(variant, seq) with a 1-seq split file, plus acc_or_deg / jitter_or_deg from
experiments/rot_smoothness_metrics/metrics.py (relative-rotation based, so invariant to the align2gt
left-multiplication). pr is cut to len(gt frames) exactly like eval_normalize.evaluate().
"""
import glob, json, os, os.path as osp, re, subprocess, sys
import numpy as np
import torch

REPO = os.getcwd()
sys.path.insert(0, osp.join(REPO, 'experiments/rot_smoothness_metrics'))
from metrics import acc_or_deg, jitter_or_deg  # noqa: E402

HERE = 'experiments/track_post_coconet'
T12 = 'experiments/track1_track2_reproduction'
SEQS = ['Date03_Sub03_chairblack_lift', 'Date03_Sub04_chairwood_lift', 'Date03_Sub03_tablesquare_lift',
        'Date03_Sub04_monitor_move', 'Date03_Sub05_suitcase', 'Date03_Sub05_yogamat']
VARIANTS = ['baseline', 'v4_noCC', 'v4_preCC', 'postCC']
KEYS = ['rot', 'transl', 'cd_obj', 'cd_hum', 'cd_comb', 'fscore_obj', 'acc_ot', 'jitter_ot', 'mpjpe', 'v2v']


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f'{pattern}: {len(hits)} matches {hits}')
    return hits[0]


def result_pth(variant, seq):
    if variant == 'baseline':
        if seq == 'Date03_Sub03_chairblack_lift':  # original baseline Step6 output missing -> re-run (run_step6_baseline.sbatch)
            return one(f'{HERE}/out_step6_baseline/*-hy3d3-{seq}_baseline/{seq}.pth')
        return one(f'output/opt/cari4d-release+step031397_{seq}_postproc-hy3d3-{seq}_postproc/{seq}.pth')
    if variant == 'v4_noCC':
        d = f'{T12}/_eval_flat' if seq == 'Date03_Sub03_chairblack_lift' else f'{T12}/_eval_flat_noCC_{seq}'
        return one(f'{d}/{seq}.pth')
    if variant == 'v4_preCC':
        return one(f'{T12}/out_step6_v4_withCoCoNet/*-hy3d3-{seq}_v4_withCoCoNet/{seq}.pth')
    if variant == 'postCC':
        return one(f'{HERE}/out_step6/*-hy3d3-{seq}_postcc/{seq}.pth')
    raise ValueError(variant)


def run_eval_normalize(variant, seq, pth):
    flat = f'{HERE}/eval_flat/{variant}_{seq}'
    os.makedirs(flat, exist_ok=True)
    link = f'{flat}/{seq}.pth'
    if osp.islink(link):
        os.remove(link)
    os.symlink(osp.realpath(pth), link)
    split = f'{HERE}/eval_flat/split_{seq}.json'
    json.dump({'test': [seq]}, open(split, 'w'))
    out = subprocess.run([sys.executable, 'tools/eval_normalize.py', f'split_file={split}', f'result_dir={flat}',
                          'align2gt=True', 'hy3d_meshes_root=data/behave-recon-meshes/behave-seqs'],
                         capture_output=True, text=True)
    m = re.search(r'all done, saved to (\S+\.json)', out.stdout)
    if out.returncode != 0 or m is None:
        print(out.stdout[-3000:], out.stderr[-3000:])
        raise RuntimeError(f'eval_normalize failed for {variant} {seq}')
    return m.group(1), json.load(open(m.group(1)))


def rot_smoothness(pth, seq):
    pr = torch.load(pth, map_location='cpu', weights_only=False)['pr']
    gt = torch.load(f'output/gt/{seq}.pth', map_location='cpu', weights_only=False)['gt']
    n = len(gt['frames'])
    R = pr['pose_abs'][:n, :3, :3].double().numpy()
    gt_R = gt['pose_abs'][:n, :3, :3].double().numpy()
    return float(acc_or_deg(R, gt_R).mean()), float(jitter_or_deg(R).mean())


def main():
    res, paths = {}, {}
    for seq in SEQS:
        res[seq] = {}
        for v in VARIANTS:
            pth = result_pth(v, seq)
            paths[f'{v}/{seq}'] = pth
            jf, d = run_eval_normalize(v, seq, pth)
            r = {k: float(d[k]) for k in KEYS}
            r['rot'] = r['rot'] * 180 / np.pi  # rad -> deg (same as the summary string)
            r['acc_or_deg'], r['jitter_or_deg'] = rot_smoothness(pth, seq)
            r['total'], r['eval_json'] = d['total'], jf
            res[seq][v] = r
            print(f'{seq:32s} {v:9s} rot={r["rot"]:7.2f} transl={r["transl"]:.3f} cd_obj={r["cd_obj"]:.3f} '
                  f'cd_hum={r["cd_hum"]:.3f} acc_or={r["acc_or_deg"]:6.2f} jitter_or={r["jitter_or_deg"]:6.2f} n={r["total"]}', flush=True)

    # frame-weighted mean over the 6 sequences (same weighting eval_normalize uses across seqs)
    allm = {}
    for v in VARIANTS:
        w = np.array([res[s][v]['total'] for s in SEQS], float)
        allm[v] = {k: float(np.sum([res[s][v][k] for s in SEQS] * w) / w.sum()) for k in KEYS + ['acc_or_deg', 'jitter_or_deg']}
    json.dump({'per_seq': res, 'all6_frame_weighted': allm, 'paths': paths}, open(f'{HERE}/eval_4way_summary.json', 'w'), indent=1)

    cols = ['rot', 'transl', 'cd_obj', 'cd_hum', 'cd_comb', 'acc_ot', 'jitter_ot', 'acc_or_deg', 'jitter_or_deg']
    lines = ['# 4-way Step6 comparison (eval_normalize align2gt=True + rot smoothness)', '',
             'rot/acc_or/jitter_or: deg, transl/cd: m, lower is better. postCC delta = postCC - baseline.', '']
    for title, table in [('ALL 6 (frame-weighted)', allm)] + [(s, res[s]) for s in SEQS]:
        lines += [f'## {title}', '| metric | ' + ' | '.join(VARIANTS) + ' | postCC - baseline |', '|' + '---|' * (len(VARIANTS) + 2)]
        for c in cols:
            vals = [table[v][c] for v in VARIANTS]
            lines.append(f'| {c} | ' + ' | '.join(f'{x:.4f}' for x in vals) + f' | {vals[3] - vals[0]:+.4f} |')
        lines.append('')
    open(f'{HERE}/eval_4way_summary.md', 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
