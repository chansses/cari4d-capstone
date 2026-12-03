"""Step 3: Track2 (hand_attach_v4.py, unchanged) driven by CoCoNet's output instead of raw FP + NLF.

Three things are swapped in before calling hand_attach_v4.run():
  - load_seq(): object pose obj_R/obj_t (anchor frames) = CoCoNet pr.pose_abs (fp_like/{seq}_all.pkl), rest unchanged
  - compute_wrist_fk(): wrist FK from CoCoNet's refined SMPL-H (postcc_human/{seq}.pkl) instead of NLF
  - the spline pkl it reads (raw = fp_poses_raw, prior = fp_poses) -> interp/{seq}_all.pkl built from fp_like
Usage: python run_hand_attach_postcc.py --seq SEQ --out_dir DIR   (writes {seq}_all_handattach_postcc.pkl)
"""
import sys, os, os.path as osp, argparse
import joblib as _joblib, numpy as np, torch
from common_postcc import HERE, TRACK
sys.path.insert(0, osp.join(TRACK, 'track2_hand_attach'))
import hand_attach_v4 as ha  # chdir()s to REPO on import

ap = argparse.ArgumentParser(); ap.add_argument('--seq', required=True); ap.add_argument('--out_dir', required=True)
args = ap.parse_args(); SEQ = args.seq
SPLINE_ORIG = f'{ha.REPO}/experiments/track1_track2_reproduction/fp_occlusion_interp/data/{SEQ}_all.pkl'
SPLINE_NEW = osp.join(HERE, f'interp/{SEQ}_all.pkl')


class _JoblibRedirect:  # hand_attach_v4.run() hardcodes the spline pkl path; redirect only that one file
    def __getattr__(self, name):
        return getattr(_joblib, name)

    def load(self, path, *a, **k):
        if osp.abspath(path) == osp.abspath(SPLINE_ORIG):
            print(f'[postcc] spline pkl -> {SPLINE_NEW}')
            path = SPLINE_NEW
        return _joblib.load(path, *a, **k)


_orig_load_seq = ha.load_seq


def load_seq_postcc(seq, views_map):
    d = _orig_load_seq(seq, views_map)
    fpl = _joblib.load(osp.join(HERE, f'fp_like/{seq}_all.pkl'))
    assert len(fpl['fp_poses']) == d['T']
    d['obj_R'] = fpl['fp_poses'][:, 0, :3, :3]
    d['obj_t'] = fpl['fp_poses'][:, 0, :3, 3]
    print(f'[postcc] load_seq: object anchors = CoCoNet pr.pose_abs ({d["T"]} frames)')
    return d


def compute_wrist_fk_postcc(seq, views_map):
    h = _joblib.load(osp.join(HERE, f'postcc_human/{seq}.pkl'))
    poses156, betas, transl = h['smpl_pose'], h['betas'], h['smpl_t']
    T = len(poses156)
    smpl = ha.get_smpl(h['gender'], hands=True, num_betas=betas.shape[-1]).to(ha.DEVICE)
    wrist_R = np.zeros((T, 2, 3, 3), dtype=np.float32); wrist_t = np.zeros((T, 2, 3), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, T, 256):
            e = min(T, s + 256)
            f = lambda x: torch.from_numpy(np.asarray(x[s:e], dtype=np.float32)).to(ha.DEVICE)
            _, joints, _, _, glb_rot = smpl(f(poses156), betas=f(betas), transl=f(transl), ret_glb_rot=True)
            joints = joints.cpu().numpy(); glb_rot = glb_rot.cpu().numpy()
            for wi, jname in enumerate(['L', 'R']):
                wrist_t[s:e, wi] = joints[:, ha.WRIST_JOINTS[jname]]
                wrist_R[s:e, wi] = glb_rot[:, ha.WRIST_JOINTS[jname]]
    print(f'[postcc] wrist FK from CoCoNet SMPL-H ({T} frames, gender {h["gender"]}, {betas.shape[-1]} betas)')
    return wrist_R, wrist_t


ha.joblib = _JoblibRedirect()
ha.load_seq = load_seq_postcc
ha.compute_wrist_fk = compute_wrist_fk_postcc
ha.run(SEQ, out_suffix='postcc', out_dir=args.out_dir)
