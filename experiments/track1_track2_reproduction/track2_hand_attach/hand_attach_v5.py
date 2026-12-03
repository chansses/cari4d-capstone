#!/usr/bin/env python3
"""
Hand-rigid-attachment v2: same core idea as v1 (hand_attach_thres015.py) but
addresses 3 diagnosed issues:

1. Wrist FK noise propagating directly (wrist rotation step mean 4.93deg/frame
   > GT object's own 3.76deg/frame, max 22deg spike) -> smooth the wrist
   trajectory BEFORE using it as the propagation driver, same Savitzky-Golay
   + relative-rotation-so(3)-vector trick as the parent conversation's Track 1
   (smooth_nonocclusion.py / experiments/rot_smoothness_metrics), applied
   over the whole sequence (wrist is never occluded, no gaps to worry about).
2. Single-frame anchor instability (anchor frames disagreed by up to 13.85deg
   from their own mean) -> ANCHOR_AVG_FRAMES 3->6, taken from the now-smoothed
   wrist trajectory (smoothing itself already reduces inter-frame disagreement).
3. Boundary discontinuity (21.93deg/0.28m jump at segment START, 6.47deg/0.04m
   at END) -> short linear/slerp blend (BLEND_LEN frames) at both segment
   boundaries between the real tracked pose just outside the segment and the
   hand-attach trajectory just inside it.
"""
import sys, os, json, argparse, copy
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # for _common.py, this folder

import glob
import numpy as np
import torch
import joblib
import trimesh
from scipy.spatial.transform import Rotation
from scipy.signal import savgol_filter

from _common import REPO, load_seq, motion_metrics
sys.path.append(REPO)
os.chdir(REPO)
from lib_smpl import get_smpl

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CONTACT_DIST_THRES = 0.15  # module-level default; run() overrides per-call from CLI args
ANCHOR_AVG_FRAMES = 6
BLEND_LEN = 6
WRIST_JOINTS = {'L': 20, 'R': 21}


def mesh_bounding_radius(seq, mesh_root=None):
    if mesh_root is None:
        mesh_root = f'{REPO}/data/behave-recon-meshes/behave-seqs'
    mesh_dir = sorted(glob.glob(f'{mesh_root}/{seq}_t*_k*_rgba'))[0]
    obj_path = f'{mesh_dir}/{mesh_dir.split("/")[-1]}_align.obj'
    mesh = trimesh.load(obj_path, process=False)
    return float(mesh.bounding_sphere.primitive.radius)


def rotmat_align(R):
    U, _, Vt = np.linalg.svd(R)
    Rp = U @ Vt
    if np.linalg.det(Rp) < 0:
        U[:, -1] *= -1
        Rp = U @ Vt
    return Rp


def load_mesh_verts_local(seq, mesh_root=None, max_verts=3000):
    if mesh_root is None:
        mesh_root = f'{REPO}/data/behave-recon-meshes/behave-seqs'
    mesh_dir = sorted(glob.glob(f'{mesh_root}/{seq}_t*_k*_rgba'))[0]
    obj_path = f'{mesh_dir}/{mesh_dir.split("/")[-1]}_align.obj'
    mesh = trimesh.load(obj_path, process=False)
    v = np.asarray(mesh.vertices, dtype=np.float32)
    if len(v) > max_verts:
        idx = np.linspace(0, len(v) - 1, max_verts).astype(int)
        v = v[idx]
    return v


def compute_wrist_fk(seq, views_map):
    kid = int(views_map[seq].lstrip('k'))
    nlf = joblib.load(f'{REPO}/data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl')
    nlf_kid_idx = nlf['kids'].index(kid)
    T = nlf['poses'].shape[0]
    gender = nlf['gender']
    poses156 = nlf['poses'][:T, nlf_kid_idx]
    betas = nlf['betas'][:T, nlf_kid_idx]
    transl = nlf['transls'][:T, nlf_kid_idx]

    smpl = get_smpl(gender, hands=True, num_betas=betas.shape[-1]).to(DEVICE)
    wrist_R = np.zeros((T, 2, 3, 3), dtype=np.float32)
    wrist_t = np.zeros((T, 2, 3), dtype=np.float32)
    BATCH = 256
    with torch.no_grad():
        for s in range(0, T, BATCH):
            e = min(T, s + BATCH)
            p = torch.from_numpy(poses156[s:e].astype(np.float32)).float().to(DEVICE)
            b = torch.from_numpy(betas[s:e].astype(np.float32)).float().to(DEVICE)
            tr = torch.from_numpy(transl[s:e].astype(np.float32)).float().to(DEVICE)
            verts, joints, _, _, glb_rot = smpl(p, betas=b, transl=tr, ret_glb_rot=True)
            joints = joints.cpu().numpy(); glb_rot = glb_rot.cpu().numpy()
            for wi, jname in enumerate(['L', 'R']):
                j = WRIST_JOINTS[jname]
                wrist_t[s:e, wi] = joints[:, j]
                wrist_R[s:e, wi] = glb_rot[:, j]
    return wrist_R, wrist_t


def smooth_trajectory(R_seq, t_seq, win=7, poly=2):
    """Same trick as Track 1's smooth_nonocclusion.py: relative-rotation
    so(3) vector for rotation (no antipodal issue since consecutive-frame
    relative rotations are always small), plain savgol for translation.
    Anchored at frame 0, cumulative composition. Applied over the WHOLE
    sequence at once (wrist is continuously tracked, never occluded)."""
    n = len(R_seq)
    if n < max(win, 5):
        return R_seq.copy(), t_seq.copy()
    t_smooth = savgol_filter(t_seq, window_length=win, polyorder=poly, axis=0)

    rel = np.matmul(R_seq[:-1].transpose(0, 2, 1), R_seq[1:])
    omega = Rotation.from_matrix(rel).as_rotvec()
    omega_smooth = savgol_filter(omega, window_length=win, polyorder=poly, axis=0)
    steps = Rotation.from_rotvec(omega_smooth).as_matrix()
    R_smooth = np.empty_like(R_seq)
    R_smooth[0] = R_seq[0]
    for i in range(n - 1):
        R_smooth[i + 1] = rotmat_align(R_smooth[i] @ steps[i])
    return R_smooth, t_smooth


def min_dist_wrist_to_mesh(wrist_pt, mesh_verts_local, obj_R, obj_t):
    world_verts = (obj_R @ mesh_verts_local.T).T + obj_t
    return float(np.linalg.norm(world_verts - wrist_pt[None, :], axis=-1).min())


def slerp(R0, R1, t):
    rel = R0.T @ R1
    ang_axis = Rotation.from_matrix(rel).as_rotvec()
    return rotmat_align(R0 @ Rotation.from_rotvec(ang_axis * t).as_matrix())


def pick_anchors_contact_then_vis(dist_arr, vis, lo, hi, thres, n_pick):
    """Search [lo,hi) (a window OUTSIDE the segment) for ONE wrist. First
    filter to frames that actually pass the contact-distance threshold
    (genuine grip), THEN among those survivors pick the n_pick with the
    highest FP visibility. This fixes a bug in the first version of this
    fix: picking purely by max-visibility (ignoring contact) landed on
    frames where the hand happened to be confidently tracked but NOT
    actually touching the object (e.g. mid-reach), which is just as wrong
    as the original problem (anchoring on a frame that doesn't represent
    genuine rigid attachment) - contact must be satisfied first, THEN
    visibility breaks ties among genuinely-in-contact candidates. Also fixes
    the original bug: within the contact-passing set, the immediately-
    adjacent-to-segment frames are systematically LOWER visibility (FP's
    own confidence ramps down before the hard occlusion cutoff), so
    preferring higher-visibility survivors avoids anchoring on the frames
    where FP's own reading was already degrading."""
    idx = np.array(range(lo, hi))
    if len(idx) == 0:
        return [], 1e9
    ok = idx[dist_arr[idx] < thres]
    if len(ok) == 0:
        return [], float(dist_arr[idx].min())  # report closest miss for diagnostics
    order = ok[np.argsort(-vis[ok])]
    picked = sorted(order[:min(n_pick, len(order))].tolist())
    return picked, float(dist_arr[picked].mean())


def rel_from_anchors(wrist_R, wrist_t, obj_R, obj_t, anchors, wi):
    rels_R, rels_t = [], []
    for a in anchors:
        Rw = wrist_R[a, wi]; tw = wrist_t[a, wi]
        Ro = obj_R[a]; to = obj_t[a]
        rels_R.append(Rw.T @ Ro)
        rels_t.append(Rw.T @ (to - tw))
    return rotmat_align(np.mean(rels_R, axis=0)), np.mean(rels_t, axis=0)


def propagate_segment(wrist_R, wrist_t, obj_R, obj_t, mesh_verts_local, vis, seg, T, thres,
                       anchor_search=80, all_segments=None):
    """v4: instead of a single fixed wrist-to-object relative transform taken
    from whichever side (pre/post) happens to be checked first, this computes
    BOTH sides' relative transforms (when both exist) and slerps/lerps
    between them across the segment. Diagnosed on Date03_Sub03_chairblack_lift:
    the v3 pre-preferring rule measured pre_rel_R vs post_rel_R disagreeing by
    up to 88.6deg (a real grip/contact-mode change between the two sides, not
    anchor noise - the anchors themselves were accurate, ~7-9deg/5-7cm vs GT),
    and picking pre-only when post was temporally closer and more accurate
    produced GT translation errors of 0.13-0.35m (matching a user-observed
    'floating' bias) vs 0.13-0.28m with post-only or blended. Blending (rather
    than always trusting whichever side is temporally closer, which flips per
    segment) is the side that never needs an oracle and was empirically closer
    to the better of the two sides on 2/3 test segments while not catastrophic
    on the third.
    """
    s, e = seg
    lo_pre, hi_pre = max(0, s - anchor_search), s
    lo_post, hi_post = e, min(T, e + anchor_search)
    # don't let the search window cross into a DIFFERENT occlusion segment -
    # obj_R/obj_t there are spline-filled, not real FP tracking, so a
    # widened window must not leak into a neighboring segment's range
    if all_segments is not None:
        for os_, oe_ in all_segments:
            if (os_, oe_) == (s, e):
                continue
            if oe_ <= s:
                lo_pre = max(lo_pre, oe_)
            if os_ >= e:
                hi_post = min(hi_post, os_)

    best_wrist, best_anch_pre, best_anch_post, best_dist = None, [], [], 1e9
    best_d_pre, best_d_post = 1e9, 1e9
    for wi in range(2):
        dist_arr = np.array([min_dist_wrist_to_mesh(wrist_t[f, wi], mesh_verts_local, obj_R[f], obj_t[f])
                              for f in range(max(0, lo_pre), min(T, hi_post))])
        offset = max(0, lo_pre)
        # build a full-length lookup so indices line up with frame numbers directly
        dist_full = np.full(T, 1e9)
        dist_full[offset:offset + len(dist_arr)] = dist_arr

        anch_pre, d_pre = pick_anchors_contact_then_vis(dist_full, vis, lo_pre, hi_pre, thres, ANCHOR_AVG_FRAMES)
        anch_post, d_post = pick_anchors_contact_then_vis(dist_full, vis, lo_post, hi_post, thres, ANCHOR_AVG_FRAMES)
        anch = anch_pre if len(anch_pre) > 0 else anch_post
        d = d_pre if len(anch_pre) > 0 else d_post
        if len(anch) > 0 and d < best_dist:
            best_dist, best_wrist, best_anch_pre, best_anch_post = d, wi, anch_pre, anch_post
            best_d_pre, best_d_post = d_pre, d_post

    if best_wrist is None:
        return None, None, None, best_dist

    print(f'    [{s},{e}) chosen wrist={best_wrist} pre_anchors={best_anch_pre} post_anchors={best_anch_post} dist={best_dist:.3f}m')

    have_pre = len(best_anch_pre) > 0
    have_post = len(best_anch_post) > 0
    if have_pre:
        relR_pre, relt_pre = rel_from_anchors(wrist_R, wrist_t, obj_R, obj_t, best_anch_pre, best_wrist)
    if have_post:
        relR_post, relt_post = rel_from_anchors(wrist_R, wrist_t, obj_R, obj_t, best_anch_post, best_wrist)

    DISAGREE_THRES_DEG = 90.0
    use_blend = have_pre and have_post
    if have_pre and have_post:
        disagree_deg = Rotation.from_matrix(relR_pre.T @ relR_post).magnitude() * 180 / np.pi
        if disagree_deg > DISAGREE_THRES_DEG:
            use_blend = False
            side = 'pre' if best_d_pre <= best_d_post else 'post'
            print(f'    [{s},{e}) pre/post disagreement {disagree_deg:.1f}deg > {DISAGREE_THRES_DEG}deg thres '
                  f'(d_pre={best_d_pre:.3f}m d_post={best_d_post:.3f}m) -> using {side}-only instead of blending')
        else:
            print(f'    [{s},{e}) pre/post relative-transform disagreement: {disagree_deg:.1f}deg '
                  f'{np.linalg.norm(relt_pre - relt_post):.3f}m -> blending across segment')

    n = e - s
    pred_R = np.zeros((n, 3, 3), dtype=np.float32)
    pred_t = np.zeros((n, 3), dtype=np.float32)
    for i, f in enumerate(range(s, e)):
        Rw = wrist_R[f, best_wrist]; tw = wrist_t[f, best_wrist]
        if use_blend:
            alpha = i / max(1, n - 1)  # 0 at segment start -> 1 at segment end
            relR = slerp(relR_pre, relR_post, alpha)
            relt = (1 - alpha) * relt_pre + alpha * relt_post
        elif have_pre and (not have_post or best_d_pre <= best_d_post):
            relR, relt = relR_pre, relt_pre
        elif have_post:
            relR, relt = relR_post, relt_post
        else:
            relR, relt = relR_pre, relt_pre
        pred_R[i] = rotmat_align(Rw @ relR)
        pred_t[i] = tw + Rw @ relt
    return pred_R, pred_t, best_wrist, best_dist


def blend_boundaries(pred_R, pred_t, raw_R, raw_t, s, e, T):
    """In-place blend the first/last BLEND_LEN frames of [s:e) toward the
    real tracked pose just outside the segment, so there's no seam."""
    n = e - s
    bl = min(BLEND_LEN, n // 2) if n >= 2 else 0
    if bl == 0:
        return pred_R, pred_t
    if s > 0:
        R_out = raw_R[s - 1]; t_out = raw_t[s - 1]
        for i in range(bl):
            w = (i + 1) / (bl + 1)  # 0(near boundary)->1(fully hand-attach)
            pred_R[i] = slerp(R_out, pred_R[i], w)
            pred_t[i] = (1 - w) * t_out + w * pred_t[i]
    if e < T:
        R_out = raw_R[e]; t_out = raw_t[e]
        for i in range(bl):
            idx = n - 1 - i
            w = (i + 1) / (bl + 1)
            pred_R[idx] = slerp(R_out, pred_R[idx], w)
            pred_t[idx] = (1 - w) * t_out + w * pred_t[idx]
    return pred_R, pred_t


def run(seq, thres_flat=None, thres_scale=None, out_suffix='v2', out_dir=None):
    radius = mesh_bounding_radius(seq)
    if thres_scale is not None:
        thres = thres_scale * radius
        print(f'{seq}: object bounding-sphere radius={radius:.3f}m, adaptive thres = {thres_scale}*radius = {thres:.3f}m')
    else:
        thres = thres_flat if thres_flat is not None else CONTACT_DIST_THRES
        print(f'{seq}: object bounding-sphere radius={radius:.3f}m, flat thres = {thres:.3f}m')

    views_map = json.load(open(f'{REPO}/splits/selected-views-map.json'))
    d = load_seq(seq, views_map)
    T = d['T']
    spline = joblib.load(f'{REPO}/experiments/track1_track2_reproduction/fp_occlusion_interp/data/{seq}_all.pkl')
    spline_R = spline['fp_poses'][:, 0, :3, :3].copy()
    spline_t = spline['fp_poses'][:, 0, :3, 3].copy()
    raw_R = spline['fp_poses_raw'][:, 0, :3, :3]
    raw_t = spline['fp_poses_raw'][:, 0, :3, 3]

    seg_info = json.load(open(f'{REPO}/experiments/track1_track2_reproduction/fp_occlusion_interp/data/{seq}_segments.json'))
    segments = seg_info['segments']

    print(f'{seq}: computing wrist FK for {T} frames...')
    wrist_R_raw, wrist_t_raw = compute_wrist_fk(seq, views_map)
    print('  smoothing wrist trajectory (savgol, win=7, poly=2)...')
    wrist_R = np.zeros_like(wrist_R_raw); wrist_t = np.zeros_like(wrist_t_raw)
    for wi in range(2):
        wrist_R[:, wi], wrist_t[:, wi] = smooth_trajectory(wrist_R_raw[:, wi], wrist_t_raw[:, wi])

    # quantify smoothing effect on the diagnosed noisy segment
    for check_seg in segments[:1]:
        s, e = check_seg
        for name, Rarr in [('raw', wrist_R_raw), ('smoothed', wrist_R)]:
            Rw = Rarr[s:e, 1]
            if len(Rw) > 1:
                rel = np.matmul(Rw[:-1].transpose(0, 2, 1), Rw[1:])
                step = Rotation.from_matrix(rel).magnitude() * 180 / np.pi
                print(f'  wrist R-wrist step in {check_seg} [{name}]: mean={step.mean():.2f} max={step.max():.2f} deg')

    mesh_verts_local = load_mesh_verts_local(seq)

    pred_R = spline_R.copy()
    pred_t = spline_t.copy()
    seg_report = []
    for seg in segments:
        s, e = seg
        pr_R, pr_t, wi, best_dist = propagate_segment(wrist_R, wrist_t, d['obj_R'], d['obj_t'], mesh_verts_local, d['vis'], seg, T, thres, all_segments=segments)
        if pr_R is None:
            seg_report.append((seg, 'fallback_spline', None, best_dist))
            continue
        pr_R, pr_t = blend_boundaries(pr_R, pr_t, raw_R, raw_t, s, e, T)
        pred_R[s:e] = pr_R
        pred_t[s:e] = pr_t
        seg_report.append((seg, 'attached', 'L' if wi == 0 else 'R', best_dist))
        print(f'    anchors for {seg}: wrist={wi} (see contact+vis anchor selection inside propagate_segment)')

    print('Segment handling:')
    for seg, mode, wi, bd in seg_report:
        print(f'  {seg}: {mode} (boundary dist={bd:.3f}m)' + (f' wrist={wi}' if wi else ''))

    # boundary continuity check after blending, on the first attached segment
    for seg, mode, wi, bd in seg_report:
        if mode == 'attached':
            s, e = seg
            jr0 = Rotation.from_matrix(raw_R[s - 1].T @ pred_R[s]).magnitude() * 180 / np.pi if s > 0 else None
            jt0 = float(np.linalg.norm(raw_t[s - 1] - pred_t[s])) if s > 0 else None
            jr1 = Rotation.from_matrix(pred_R[e - 1].T @ raw_R[e]).magnitude() * 180 / np.pi if e < T else None
            jt1 = float(np.linalg.norm(pred_t[e - 1] - raw_t[e])) if e < T else None
            fmt = lambda x, u: f'{x:.2f}{u}' if x is not None else 'N/A(seg touches sequence edge)'
            print(f'  POST-BLEND boundary check {seg}: start jump dR={fmt(jr0,"deg")} dt={fmt(jt0,"m")} | end jump dR={fmt(jr1,"deg")} dt={fmt(jt1,"m")}')

    # ---- evaluation ----
    print(f'\n=== {seq}: pose accuracy (rot deg / transl m), spline vs hand-attach-v2 ===')
    all_sp_r, all_sp_t, all_ha_r, all_ha_t = [], [], [], []
    for seg in segments:
        s, e = seg
        if not d['has_gt'][s:e].any():
            continue
        gi = np.where(d['has_gt'][s:e])[0] + s
        if len(gi) == 0:
            continue
        gt_R = d['gt_R'][gi]; gt_t = d['gt_t'][gi]

        def rot_err(Rp, Rg):
            rel = np.matmul(Rp.transpose(0, 2, 1), Rg)
            return Rotation.from_matrix(rel).magnitude() * 180 / np.pi

        sp_r = rot_err(spline_R[gi], gt_R); sp_t = np.linalg.norm(spline_t[gi] - gt_t, axis=-1)
        ha_r = rot_err(pred_R[gi], gt_R); ha_t = np.linalg.norm(pred_t[gi] - gt_t, axis=-1)
        print(f'  {seg} n={len(gi)}: spline rot={sp_r.mean():.2f} transl={sp_t.mean():.3f}  |  hand-attach-v2 rot={ha_r.mean():.2f} transl={ha_t.mean():.3f}')
        all_sp_r.append(sp_r); all_sp_t.append(sp_t); all_ha_r.append(ha_r); all_ha_t.append(ha_t)

    if all_sp_r:
        cat = lambda L: np.concatenate(L)
        print(f'  OVERALL: spline rot={cat(all_sp_r).mean():.2f} transl={cat(all_sp_t).mean():.3f}  |  '
              f'hand-attach-v2 rot={cat(all_ha_r).mean():.2f} transl={cat(all_ha_t).mean():.3f}')

    print(f'\n=== {seq}: motion-tracking (rot_step_ratio, ~1=matches GT) ===')
    for seg in segments:
        s, e = seg
        if not d['has_gt'][s:e].any():
            continue
        gi = np.where(d['has_gt'][s:e])[0] + s
        if len(gi) < 3:
            continue
        gt_R = d['gt_R'][gi]; gt_t = d['gt_t'][gi]
        m_sp = motion_metrics(spline_R[gi], spline_t[gi], gt_R, gt_t)
        m_ha = motion_metrics(pred_R[gi], pred_t[gi], gt_R, gt_t)
        print(f'  {seg}: spline ratio={m_sp["rot_step_ratio"]:.2f}  |  hand-attach-v2 ratio={m_ha["rot_step_ratio"]:.2f}')

    out = copy.deepcopy(spline)
    new_fp = out['fp_poses'].copy()
    new_fp[:, 0, :3, :3] = pred_R
    new_fp[:, 0, :3, 3] = pred_t
    out['fp_poses'] = new_fp
    out['fp_poses_raw'] = spline['fp_poses_raw']
    out['interp_segments'] = segments
    out['hand_attach_report'] = seg_report
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
    os.makedirs(out_dir, exist_ok=True)
    out_path = f'{out_dir}/{seq}_all_handattach_{out_suffix}.pkl'
    joblib.dump(out, out_path)
    print(f'\nwrote {out_path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--thres_flat', type=float, default=None)
    ap.add_argument('--thres_scale', type=float, default=None, help='if set, thres = thres_scale * object bounding-sphere radius, overrides --thres_flat')
    ap.add_argument('--out_suffix', default='v2')
    ap.add_argument('--out_dir', default=None, help='defaults to ./out next to this script')
    args = ap.parse_args()
    run(args.seq, thres_flat=args.thres_flat, thres_scale=args.thres_scale, out_suffix=args.out_suffix, out_dir=args.out_dir)
