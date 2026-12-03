"""Step 1: FP-format pkl whose object pose is CoCoNet's refined pose (Step5 pr.pose_abs), plus CoCoNet's human.

fp_like/{seq}_all.pkl: copy of data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl with fp_poses[:, 0] replaced
by pr.pose_abs (same camera, frames are 1:1 with FP - checked by inspect_inputs.py). visibility etc. stay FP's, so the
occlusion segments are the same as in the earlier Track experiments.
postcc_human/{seq}.pkl: pr smpl_pose (T,156) / smpl_t (T,3) / betas (T,10) + NLF gender, used for the Track2 wrist FK.
Usage: python make_postcc_inputs.py --seq SEQ
"""
import argparse, copy, os, os.path as osp
import joblib, numpy as np, torch
from common_postcc import REPO, HERE, step5_pth

ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); seq = ap.parse_args().seq
d = torch.load(step5_pth(seq), map_location='cpu', weights_only=False)
fp = joblib.load(osp.join(REPO, f'data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl'))
nlf = joblib.load(osp.join(REPO, f'data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl'))
tag = lambda f: f.split('/')[-1]
assert [tag(f) for f in d['pr']['frames']] == [tag(f) for f in fp['frames']], f'{seq}: Step5 pr frames != FP frames'
assert np.allclose(np.asarray(d['in']['pose_abs']), fp['fp_poses'][:, 0], atol=1e-4), f'{seq}: Step5 in.pose_abs != FP'

pr_pose = np.asarray(d['pr']['pose_abs'], dtype=fp['fp_poses'].dtype)
out = copy.deepcopy(fp)
out['fp_poses'] = fp['fp_poses'].copy()
out['fp_poses'][:, 0] = pr_pose
out['postcc_source'] = step5_pth(seq)
dR = np.matmul(fp['fp_poses'][:, 0, :3, :3].transpose(0, 2, 1), pr_pose[:, :3, :3])
ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
dt = np.linalg.norm(fp['fp_poses'][:, 0, :3, 3] - pr_pose[:, :3, 3], axis=-1)
print(f'{seq}: {len(pr_pose)} frames, CoCoNet vs FP object pose: rot change median {np.median(ang):.2f} deg '
      f'(max {ang.max():.1f}), transl change median {np.median(dt)*100:.2f} cm (max {dt.max()*100:.1f})')
for sub in ('fp_like', 'postcc_human'):
    os.makedirs(osp.join(HERE, sub), exist_ok=True)
joblib.dump(out, osp.join(HERE, f'fp_like/{seq}_all.pkl'))
hum = {k: np.asarray(d['pr'][k]) for k in ('smpl_pose', 'smpl_t', 'betas')}
hum['gender'] = nlf['gender']; hum['frames'] = [tag(f) for f in d['pr']['frames']]
joblib.dump(hum, osp.join(HERE, f'postcc_human/{seq}.pkl'))
print(f'  wrote fp_like/{seq}_all.pkl, postcc_human/{seq}.pkl')
