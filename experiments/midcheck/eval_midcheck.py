"""Mid-training check: CoCoNet (Step5) output of a self-trained checkpoint vs the released checkpoint's Step5 output on
the same 6 Date03 sequences (same as experiments/track_post_coconet). Step6 is NOT run (network-only check).
Metrics: official tools/eval_normalize.py (align2gt=True) once per (variant, seq) with a 1-seq split, plus rotation
smoothness — same procedure as experiments/track_post_coconet/eval_4way.py (run_eval_normalize / rot_smoothness copied).
Run from the repo root inside the container. Usage: eval_midcheck.py TAG CKPT_NAME   (e.g. mid10k step010000)"""
import glob, json, os, os.path as osp, re, subprocess, sys
import numpy as np
import torch

REPO = os.getcwd()
sys.path.insert(0, osp.join(REPO, 'experiments/rot_smoothness_metrics'))
from metrics import acc_or_deg, jitter_or_deg  # noqa: E402

HERE = 'experiments/midcheck'
SEQS = ['Date03_Sub03_chairblack_lift', 'Date03_Sub04_chairwood_lift', 'Date03_Sub03_tablesquare_lift',
        'Date03_Sub04_monitor_move', 'Date03_Sub05_suitcase', 'Date03_Sub05_yogamat']
KEYS = ['rot', 'transl', 'cd_obj', 'cd_hum', 'cd_comb', 'fscore_obj', 'acc_ot', 'jitter_ot', 'mpjpe', 'v2v']
TAG, CK = sys.argv[1], sys.argv[2]


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f'{pattern}: {len(hits)} matches {hits}')
    return hits[0]


def result_pth(variant, seq):
    if variant == 'release':  # released ckpt Step5 outputs (inputs of the baseline Step6 in track_post_coconet)
        if seq == 'Date03_Sub03_chairblack_lift':
            return one(f'output/coconet/cari4d-release+step031397_chairblack_lift_fresh/{seq}.pth')
        return one(f'output/coconet/cari4d-release+step031397_{seq}_postproc/{seq}.pth')
    return one(f'output/coconet/cari4d-behave56+{CK}_{seq}_{TAG}/{seq}.pth')


def run_eval_normalize(variant, seq, pth):
    flat = f'{HERE}/eval_flat/{TAG}_{variant}_{seq}'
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
    variants = ['release', TAG]
    res = {}
    for seq in SEQS:
        res[seq] = {}
        for v in variants:
            pth = result_pth(v, seq)
            jf, d = run_eval_normalize(v, seq, pth)
            r = {k: float(d[k]) for k in KEYS}
            r['rot'] = r['rot'] * 180 / np.pi
            r['acc_or_deg'], r['jitter_or_deg'] = rot_smoothness(pth, seq)
            r['total'], r['eval_json'], r['pth'] = d['total'], jf, pth
            res[seq][v] = r
            print(f'{seq:32s} {v:8s} rot={r["rot"]:7.2f} transl={r["transl"]:.3f} cd_obj={r["cd_obj"]:.3f} '
                  f'cd_hum={r["cd_hum"]:.3f} cd_comb={r["cd_comb"]:.3f} n={r["total"]}', flush=True)
    allm = {}
    for v in variants:
        w = np.array([res[s][v]['total'] for s in SEQS], float)
        allm[v] = {k: float(np.sum([res[s][v][k] for s in SEQS] * w) / w.sum()) for k in KEYS + ['acc_or_deg', 'jitter_or_deg']}
    lines = [f'# Mid-training check {TAG} ({CK}) vs released ckpt — CoCoNet (Step5) output only, eval_normalize align2gt',
             '', 'rot/acc_or/jitter_or: deg, transl/cd: m, lower is better (fscore higher).', '']
    for title, table in [('ALL 6 (frame-weighted)', allm)] + [(s, res[s]) for s in SEQS]:
        lines += [f'## {title}', f'| metric | release | {TAG} | diff |', '|---|---|---|---|']
        for k in KEYS + ['acc_or_deg', 'jitter_or_deg']:
            a, b = table['release'][k], table[TAG][k]
            lines.append(f'| {k} | {a:.4f} | {b:.4f} | {b - a:+.4f} |')
        lines.append('')
    open(f'{HERE}/{TAG}_summary.md', 'w').write('\n'.join(lines))
    json.dump({'per_seq': res, 'all': allm}, open(f'{HERE}/{TAG}_summary.json', 'w'), indent=1)
    print('\n'.join(lines[:20]))


if __name__ == '__main__':
    main()
