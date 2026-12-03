"""Inspect baseline Step5 (CoCoNet) outputs vs FP / NLF frame axes for the 6 Track sequences (read-only)."""
import joblib, torch, json, numpy as np
SEQS = ['Date03_Sub03_chairblack_lift', 'Date03_Sub04_chairwood_lift', 'Date03_Sub03_tablesquare_lift',
        'Date03_Sub04_monitor_move', 'Date03_Sub05_suitcase', 'Date03_Sub05_yogamat']
def step5_pth(seq):
    if seq == 'Date03_Sub03_chairblack_lift':
        return 'output/coconet/cari4d-release+step031397_chairblack_lift_fresh/Date03_Sub03_chairblack_lift.pth'
    return f'output/coconet/cari4d-release+step031397_{seq}_postproc/{seq}.pth'
tag = lambda f: f.split('/')[-1]
for seq in SEQS:
    d = torch.load(step5_pth(seq), map_location='cpu', weights_only=False)
    fp = joblib.load(f'data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl')
    nlf = joblib.load(f'data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl')
    seg = json.load(open(f'experiments/track1_track2_reproduction/fp_occlusion_interp/data/{seq}_segments.json'))
    print(f'=== {seq}')
    for k in ('pr', 'in'):
        print(f'  {k}:', {kk: tuple(getattr(v, "shape", (len(v),))) for kk, v in d[k].items()})
    prf = [tag(f) for f in d['pr']['frames']]; fpf = [tag(f) for f in fp['frames']]
    print(f'  pr frames {len(prf)} unique {len(set(prf))} first {prf[0]} last {prf[-1]} | FP frames {len(fpf)} {fpf[0]}..{fpf[-1]}'
          f' | NLF frames {len(nlf["frames"])} kids {nlf["kids"]} gender {nlf.get("gender")} betas {np.asarray(nlf["betas"]).shape}')
    fpi = {f: i for i, f in enumerate(fpf)}
    miss = [f for f in prf if f not in fpi]
    idx = np.array([fpi[f] for f in prf if f in fpi])
    print(f'  pr frames missing in FP: {len(miss)} | pr->FP index contiguous: {bool(len(idx) and (np.diff(idx) == 1).all())}'
          f' range {idx.min()}-{idx.max()} | segments {seg["segments"]}')
    same_in = np.allclose(np.asarray(d['in']['pose_abs']), fp['fp_poses'][idx, 0], atol=1e-4)
    print(f'  in.pose_abs == FP fp_poses[:,0] on those frames: {same_in}')
