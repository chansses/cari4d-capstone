#!/usr/bin/env python3
"""
Apply Track1 (non-occlusion smoothing) + Track2 (occlusion hand-attach v4) to the 4-camera FP output of one TRAINING
sequence, producing a new {seq}_all.pkl with the same keys/shapes as data/behave_train_fresh/fp/{seq}_all.pkl
(only 'fp_poses' replaced; original kept as 'fp_poses_raw'), so prep/render_fp_nlf.py can read it via --fp_root.

Same steps and parameters as experiments/track1_track2_reproduction/run_reproduction.sh (Date03, 1 camera), applied
per camera k on fp_poses[:, k:k+1]. All algorithm functions are imported unchanged from that folder:
  detect_occlusion.find_segments/merge_close (vis 0.5, min_len 2, merge_gap 3)
  -> interpolate_object_pose.interpolate_segment (context 30)
  -> Track1 smooth_nonocclusion (window 7, polyorder 2, max_step_deg 20) on the spline-filled poses
  -> Track2 hand_attach_v4 smooth_trajectory/propagate_segment/blend_boundaries (flat thres 0.15 m)
  -> combine_track1_track2 splice rule (non-occluded runs from Track1, segments from Track2, with coverage checks).
Only the data sources differ from the Date03 scripts (which hardcode Date03 paths):
  wrist FK from the training NLF params (same get_smpl call as hand_attach_v4.compute_wrist_fk, camera k),
  object mesh = centered BEHAVE GT template (what training FP/render use) instead of the Hunyuan3D mesh,
  FP/NLF frames matched by frame name (training FP may be trimmed to the GT range).

Usage (repo root, in container): python experiments/track_train_data/track_train_seq.py SEQ [--out_dir ...]
"""
import argparse
import copy
import os
import os.path as osp
import sys

import joblib
import numpy as np
import torch
import trimesh

HERE = osp.dirname(osp.abspath(__file__))
T12 = osp.join(HERE, '..', 'track1_track2_reproduction')
sys.path.insert(0, osp.join(T12, 'fp_occlusion_interp'))
sys.path.insert(0, osp.join(T12, 'track1_nonocc_smoothing'))
sys.path.insert(0, osp.join(T12, 'track2_hand_attach'))
from detect_occlusion import find_segments, merge_close  # noqa: E402
from interpolate_object_pose import grow_anchor_window, interpolate_segment  # noqa: E402
from smooth_nonocclusion import (non_occluded_runs, split_by_rotation_outliers,  # noqa: E402
                                 smooth_run_rotation, smooth_run_translation)
import hand_attach_v4 as ha  # noqa: E402  (chdir's to the repo root on import)
from lib_smpl import get_smpl  # noqa: E402
from behave_data.utils import _mesh_template  # noqa: E402

VIS_THRES, MIN_LEN, MERGE_GAP = 0.5, 2, 3      # detect_occlusion.py defaults
CONTEXT = 30                                   # interpolate_object_pose.py default
WIN, POLY, MAX_STEP = 7, 2, 20.0               # run_reproduction.sh Track1 args
THRES = ha.CONTACT_DIST_THRES                  # 0.15 m, run_reproduction.sh passes no --thres_* flag


def wrist_fk(nlf, kid, nidx):
    """hand_attach_v4.compute_wrist_fk with the NLF dict passed in (that function hardcodes the Date03 path)."""
    k = nlf['kids'].index(kid)
    poses156 = nlf['poses'][nidx, k]
    betas = nlf['betas'][nidx, k]
    transl = nlf['transls'][nidx, k]
    smpl = get_smpl(nlf['gender'], hands=True, num_betas=betas.shape[-1]).to(ha.DEVICE)
    T = len(nidx)
    wrist_R = np.zeros((T, 2, 3, 3), dtype=np.float32)
    wrist_t = np.zeros((T, 2, 3), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, T, 256):
            e = min(T, s + 256)
            p = torch.from_numpy(poses156[s:e].astype(np.float32)).to(ha.DEVICE)
            b = torch.from_numpy(betas[s:e].astype(np.float32)).to(ha.DEVICE)
            tr = torch.from_numpy(transl[s:e].astype(np.float32)).to(ha.DEVICE)
            _, joints, _, _, glb_rot = smpl(p, betas=b, transl=tr, ret_glb_rot=True)
            joints = joints.cpu().numpy(); glb_rot = glb_rot.cpu().numpy()
            for wi, jname in enumerate(['L', 'R']):
                j = ha.WRIST_JOINTS[jname]
                wrist_t[s:e, wi] = joints[:, j]
                wrist_R[s:e, wi] = glb_rot[:, j]
    return wrist_R, wrist_t


def template_verts(obj_dir, obj, max_verts=3000):
    """hand_attach_v4.load_mesh_verts_local subsampling, on the centered GT template."""
    v = np.asarray(trimesh.load(osp.join(obj_dir, _mesh_template[obj]), process=False).vertices, dtype=np.float32)
    if len(v) > max_verts:
        v = v[np.linspace(0, len(v) - 1, max_verts).astype(int)]
    return v


def track_one_camera(P, vis, wrist_R, wrist_t, mesh_verts):
    """P: (T,4,4) raw FP of one camera, vis: (T,). Returns new (T,4,4) and a report dict."""
    T = len(P)
    raw_R, raw_t = P[:, :3, :3].copy(), P[:, :3, 3].copy()

    # detect_occlusion.main
    segments = [s for s in find_segments(vis < VIS_THRES) if s[1] - s[0] >= MIN_LEN]
    segments = merge_close(segments, MERGE_GAP)

    # camera where the object is never visible (e.g. Date01_Sub01_chairblack_sit k1, max vis 0.31): no anchors for
    # the spline, no non-occluded run for Track1 -> keep raw FP for this camera
    good = vis >= VIS_THRES
    if not good.any():
        return P.copy(), dict(segments=segments, nonocc_runs=[], outlier_jumps=0, hand_attach=[], spline_failed=[],
                              n_occ=T, n_attached=0, skipped_no_visible=True)

    # interpolate_object_pose.main; RotationSpline yields NaN when two consecutive anchors differ by ~180 deg
    # (FP flip, e.g. Date04_Sub05_boxlong k1 179.94 deg) -> keep raw FP as this segment's spline base/fallback
    times = np.arange(T, dtype=np.float64)
    sp_R, sp_t = raw_R.copy(), raw_t.copy()
    spline_failed = []
    for s, e in segments:
        try:
            it, ir, _, _ = interpolate_segment(times, raw_t, raw_R, good, s, e, context=CONTEXT)
        except ValueError as ex:
            spline_failed.append(((s, e), str(ex)))
            continue
        sp_t[s:e], sp_R[s:e] = it, ir

    # Track1: smooth_nonocclusion.main on the spline-filled poses
    runs = non_occluded_runs(T, segments)
    t1_R, t1_t = sp_R.copy(), sp_t.copy()
    n_jumps = 0
    for a, b in runs:
        subs = split_by_rotation_outliers(sp_R[a:b], MAX_STEP)
        n_jumps += len(subs) - 1
        for sa, sb in subs:
            t1_t[a + sa:a + sb] = smooth_run_translation(sp_t[a + sa:a + sb], WIN, POLY)
            t1_R[a + sa:a + sb] = smooth_run_rotation(sp_R[a + sa:a + sb], WIN, POLY)

    # Track2: hand_attach_v4.run (spline poses as base/fallback, raw FP for anchors and boundary blending)
    wR = np.zeros_like(wrist_R); wt = np.zeros_like(wrist_t)
    for wi in range(2):
        wR[:, wi], wt[:, wi] = ha.smooth_trajectory(wrist_R[:, wi], wrist_t[:, wi])
    t2_R, t2_t = sp_R.copy(), sp_t.copy()
    seg_report = []
    for seg in segments:
        s, e = seg
        pr_R, pr_t, wi, dist = ha.propagate_segment(wR, wt, raw_R, raw_t, mesh_verts, vis, seg, T, THRES,
                                                    all_segments=segments)
        if pr_R is None:
            seg_report.append((seg, 'fallback_spline', None, dist))
            continue
        pr_R, pr_t = ha.blend_boundaries(pr_R, pr_t, raw_R, raw_t, s, e, T)
        t2_R[s:e], t2_t[s:e] = pr_R, pr_t
        seg_report.append((seg, 'attached', 'L' if wi == 0 else 'R', dist))

    # combine_track1_track2.combine
    out_R, out_t = t2_R.copy(), t2_t.copy()
    covered = np.zeros(T, dtype=bool)
    for a, b in runs:
        out_R[a:b], out_t[a:b] = t1_R[a:b], t1_t[a:b]
    for a, b in list(runs) + [tuple(s) for s in segments]:
        assert not covered[a:b].any(), f'overlap in {(a, b)}'
        covered[a:b] = True
    assert covered.all(), f'{int((~covered).sum())} frames not covered'

    Pn = P.copy()
    Pn[:, :3, :3], Pn[:, :3, 3] = out_R, out_t
    rep = dict(segments=segments, nonocc_runs=runs, outlier_jumps=n_jumps, hand_attach=seg_report,
               spline_failed=spline_failed, n_occ=int(sum(e - s for s, e in segments)),
               n_attached=sum(1 for r in seg_report if r[1] == 'attached'), skipped_no_visible=False)
    return Pn, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--fp_dir', default='data/behave_train_fresh/fp')
    ap.add_argument('--nlf_dir', default='data/behave_train_fresh/nlf-smplh-gender-sepK-2unidepth-aligned')
    ap.add_argument('--obj_dir', default='data/behave_gt_objects/objects_centered')
    ap.add_argument('--out_dir', default='data/behave_train_fresh/fp_track12')
    a = ap.parse_args()

    fp = joblib.load(osp.join(a.fp_dir, f'{a.seq}_all.pkl'))
    nlf = joblib.load(osp.join(a.nlf_dir, f'{a.seq}_params.pkl'))
    frames = list(fp['frames'])
    T, ncam = fp['fp_poses'].shape[:2]
    assert fp['fp_poses'].shape == (T, ncam, 4, 4) and fp['visibility'].shape[:2] == (T, ncam), \
        {k: getattr(v, 'shape', None) for k, v in fp.items()}
    nlf_frames = list(nlf['frames'])
    nidx = np.array([nlf_frames.index(f) for f in frames])  # raises if an FP frame has no NLF frame
    obj = a.seq.split('_')[2]
    mesh_verts = template_verts(a.obj_dir, obj)
    print(f'{a.seq}: {T} frames, {ncam} cameras, NLF kids {nlf["kids"]} ({len(nlf_frames)} frames), object {obj}, '
          f'template {len(mesh_verts)} verts, device {ha.DEVICE}', flush=True)

    new_poses = fp['fp_poses'].copy()
    reports = []
    for k in range(ncam):
        wrist_R, wrist_t = wrist_fk(nlf, k, nidx)
        new_poses[:, k], rep = track_one_camera(fp['fp_poses'][:, k], np.asarray(fp['visibility'][:, k]).reshape(-1),
                                                wrist_R, wrist_t, mesh_verts)
        reports.append(rep)
        print(f'  k{k}: {len(rep["segments"])} occlusion segment(s), {rep["n_occ"]} occluded frames '
              f'({100 * rep["n_occ"] / T:.1f}%), hand-attached {rep["n_attached"]}/{len(rep["segments"])}, '
              f'{rep["outlier_jumps"]} rotation jump(s) >{MAX_STEP:.0f} deg kept as run breaks'
              + (' | SKIPPED (no visible frame), raw FP kept' if rep['skipped_no_visible'] else '')
              + (f' | spline failed on {[s for s, _ in rep["spline_failed"]]}, raw FP as base there'
                 if rep['spline_failed'] else ''), flush=True)

    out = copy.deepcopy(fp)
    out['fp_poses'] = new_poses
    out['fp_poses_raw'] = fp['fp_poses']
    out['track_report'] = reports
    os.makedirs(a.out_dir, exist_ok=True)
    path = osp.join(a.out_dir, f'{a.seq}_all.pkl')
    joblib.dump(out, path)
    print('saved', path)


if __name__ == '__main__':
    main()
