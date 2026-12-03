"""Compare training-data FP object poses with BEHAVE GT, per camera (read-only, saves nothing).

GT in camera k = w2c_k @ [R(obj_angles) | obj_trans]; w2c from calibs via load_kinect_poses_back
(same as fp_filter_2dir.py:load_gt_data for behave). Frames matched by frame string, not by index.
Also: old FP (uncentered template) @ Translate(c) vs new FP (centered template), where
c = vertex mean of the original simplified template (BEHAVE centering convention).

Usage (repo root): python check_fp_vs_gt.py <seq> <fp_dir> <old_fp_dir> <packed_dir> <calib_root> <raw_objects_dir>
"""
import sys, os.path as osp
import joblib, numpy as np, trimesh
from scipy.spatial.transform import Rotation as R
from behave_data.utils import load_kinect_poses_back, _mesh_template

seq, fp_dir, old_dir, packed_dir, calib_root, raw_obj = sys.argv[1:7]
new = joblib.load(osp.join(fp_dir, f'{seq}_all.pkl'))
print('fp keys:', {k: getattr(v, 'shape', len(v) if hasattr(v, '__len__') else v) for k, v in new.items()})
old = joblib.load(osp.join(old_dir, f'{seq}_all.pkl')) if old_dir != '-' else None  # '-' = no old run to compare
pk = joblib.load(osp.join(packed_dir, f'{seq}_GT-packed.pkl'))
obj = seq.split('_')[2]
c = trimesh.load(osp.join(raw_obj, _mesh_template[obj]), process=False).vertices.mean(0)
print(f'object {obj}, template center c = {c.round(4)} (|c| {np.linalg.norm(c):.3f} m)')

frames = list(new['frames'])
assert old is None or list(old['frames']) == frames, 'old/new frames differ'
pidx = [pk['frames'].index(f) for f in frames]  # raises if a frame is missing in GT
gt_w = np.tile(np.eye(4), (len(pidx), 1, 1))
gt_w[:, :3, :3] = R.from_rotvec(pk['obj_angles'][pidx]).as_matrix()
gt_w[:, :3, 3] = pk['obj_trans'][pidx]
rots, trans = load_kinect_poses_back(osp.join(calib_root, seq.split('_')[0], 'config'), [0, 1, 2, 3])
Tc = np.eye(4); Tc[:3, 3] = c
# object symmetries used by the training loss (pose_gt_symm ... .min(-1)); structure printed, used if (N,3,3)/(N,4,4)
SYM = None
try:
    sd = joblib.load('assets/behave-symmetries.pkl')
    e = sd.get(obj) if isinstance(sd, dict) else None
    print('symmetry file: type', type(sd).__name__, 'keys sample', list(sd)[:5] if isinstance(sd, dict) else '-',
          '| entry for', obj, ':', type(e).__name__, getattr(e, 'shape', len(e) if hasattr(e, '__len__') else e))
    if e is not None:
        e = np.asarray(e)
        if e.ndim == 3 and e.shape[1:] in [(3, 3), (4, 4)]:
            SYM = e[:, :3, :3]
except Exception as ex:
    print('symmetry file not used:', ex)


def rot_deg(A, B):
    return np.degrees(np.linalg.norm(R.from_matrix(np.einsum('nji,njk->nik', A, B)).as_rotvec(), axis=1))


def stats(x):
    return f'mean {x.mean():7.2f}  median {np.median(x):7.2f}  p90 {np.percentile(x, 90):7.2f}'


print(f'frames {len(frames)}; poses new {new["fp_poses"].shape}' + (f', old {old["fp_poses"].shape}' if old is not None else ''))
for k in range(4):
    w2c = np.eye(4); w2c[:3, :3] = rots[k]; w2c[:3, 3] = trans[k]
    gt = w2c[None] @ gt_w
    vis = new['visibility'][:, k] >= 0.5 if 'visibility' in new else None
    pn = new['fp_poses'][:, k]
    runs = [('new (centered tmpl)', pn)]
    if old is not None:
        po = old['fp_poses'][:, k]
        po_c = po @ Tc
        runs += [('old raw', po), ('old @ T(c)', po_c)]
    print(f'\n== camera k{k}: ' + (f'visible frames (visibility>=0.5) {vis.sum()}/{len(vis)}' if vis is not None else 'no visibility key'))
    for name, P in runs:
        re, te = rot_deg(P[:, :3, :3], gt[:, :3, :3]), np.linalg.norm(P[:, :3, 3] - gt[:, :3, 3], axis=1) * 100
        print(f'  {name:20s} vs GT | all: rot(deg) {stats(re)} | trans(cm) {stats(te)}')
        if vis is not None:
            print(f'  {"":20s}         | vis: rot(deg) {stats(re[vis])} | trans(cm) {stats(te[vis])}')
        print(f'  {"":20s}         | frames rot>90deg: {(re > 90).sum()}/{len(re)} ({(re > 90).mean()*100:.1f}%)')
        if SYM is not None:  # min over symmetric versions of GT: R_gt @ S
            rs = np.min(np.stack([rot_deg(P[:, :3, :3], gt[:, :3, :3] @ S[None]) for S in SYM], 0), 0)
            print(f'  {"":20s}  symm-aware | all: rot(deg) {stats(rs)} | frames rot>90deg: {(rs > 90).sum()}/{len(rs)}'
                  + (f' | vis: rot(deg) {stats(rs[vis])}' if vis is not None else ''))
    if old is None:
        continue
    d_r = rot_deg(po_c[:, :3, :3], pn[:, :3, :3])
    d_t = np.linalg.norm(po_c[:, :3, 3] - pn[:, :3, 3], axis=1) * 100
    print(f'  old@T(c) vs new      | rot diff(deg) {stats(d_r)} | trans diff(cm) {stats(d_t)}'
          f' | frames identical (<0.1deg & <0.1cm): {((d_r < 0.1) & (d_t < 0.1)).sum()}/{len(d_r)}')
