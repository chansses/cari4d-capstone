"""Step 5: Step6 (opt_refineout.py) input = baseline Step5 output with ONLY pr.pose_abs replaced by Track1+2's result.

Unlike track1_track2_reproduction/build_step5free_input.py (which puts the new pose into `in` and copies `in` to `pr`,
i.e. drops CoCoNet's refinement), this keeps CoCoNet's pr (refined human pose, contact_logits) and gt/in untouched.
opt_refineout.py starts its optimisation from pth['pr'].
Usage: python build_postcc_step6_input.py --seq SEQ --combined_pkl P --out_pth P
"""
import argparse, copy, os, os.path as osp
import joblib, numpy as np, torch
from common_postcc import step5_pth

ap = argparse.ArgumentParser()
ap.add_argument('--seq', required=True); ap.add_argument('--combined_pkl', required=True); ap.add_argument('--out_pth', required=True)
a = ap.parse_args()
d = torch.load(step5_pth(a.seq), map_location='cpu', weights_only=False)
c = joblib.load(a.combined_pkl)
tag = lambda f: f.split('/')[-1]
assert [tag(f) for f in c['frames']] == [tag(f) for f in d['pr']['frames']], 'combined frames != Step5 pr frames'
old = d['pr']['pose_abs']
new = torch.as_tensor(np.asarray(c['fp_poses'][:, 0]), dtype=old.dtype if torch.is_tensor(old) else torch.float32)
pr = copy.deepcopy(d['pr']); pr['pose_abs'] = new
changed = float((torch.linalg.norm(torch.as_tensor(np.asarray(old)).float() - new.float(), dim=(1, 2)) > 1e-6).float().mean())
os.makedirs(osp.dirname(osp.abspath(a.out_pth)), exist_ok=True)
torch.save({'gt': d['gt'], 'in': d['in'], 'pr': pr}, a.out_pth)
print(f'{a.seq}: {len(new)} frames, {changed*100:.1f}% of pr.pose_abs changed by Track1+2 -> {a.out_pth}')
