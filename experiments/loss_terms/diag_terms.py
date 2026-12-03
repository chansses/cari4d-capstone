"""Does the new loss actually measure / reduce what it is meant to? Same batches, 4 variants:
  input    : FP perturbed pose (network not applied; object terms only)
  base600  : baseline run cari4d-behave56 step000600 (same #steps as the short ext run)
  ext600   : loss-term run loss_terms_all_short step000600
  base31k  : baseline final step031219 (reference)
Loss values come from ExtTrainer.extra_losses (weights 1, hoi_occ_weight 1). Interpretable metrics added:
  drot_err  : geodesic angle of (dR_pr)(dR_gt)^T between consecutive frames [deg], mean and % > 30 deg
  rot_err   : per-frame rotation error, min over symmetries (pose_gt_symm) [deg]
  trans_err : per-frame object translation error [cm]
  hoi_err   : on GT-contact frames, |(wrist-obj)_pr - (wrist-obj)_gt| [cm]
Usage: python experiments/loss_terms/diag_terms.py <TRAIN_ARGS> w_obj_rvelo=1 ... diag_ntrain=40 diag_nval=20 diag_out=...
"""
import sys, os, json
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'experiments', 'loss_terms'))
import numpy as np, torch
from omegaconf import OmegaConf
from trainer_ext import ExtTrainer, get_config, ExtConfig
import __main__
__main__.ExtConfig = ExtConfig  # ckpts from trainer_ext.py runs pickle cfg as __main__.ExtConfig

CK = {'base600': '/data/chanse0727/cari4d_train/cari4d-behave56/step000600.pth',
      'ext600': '/data/chanse0727/cari4d_train/loss_terms_all_short/step000600.pth',
      'base31k': '/data/chanse0727/cari4d_train/cari4d-behave56/step031219.pth'}
cli0 = OmegaConf.from_cli()
NT, NV = int(cli0.get('diag_ntrain', 40)), int(cli0.get('diag_nval', 20))
OUT = cli0.get('diag_out', 'experiments/loss_terms/out/diag_terms_sym')
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if not a.startswith('diag_')] + [f'ckpt_file={CK["base600"]}']
torch.manual_seed(0); np.random.seed(0)
cfg = get_config()
tr = ExtTrainer(cfg)
model = tr.model
model.eval()


def load_sd(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)['model']
    own = model.state_dict()
    sd = {k: v for k, v in sd.items() if not (k in ['pos_embed.pe', 'time_pose.pe'] and v.shape != own[k].shape)}
    return sd


SDS = {k: load_sd(p) for k, p in CK.items()}
for k, sd in SDS.items():
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f'{k}: missing {len(miss)} unexpected {len(unexp)}', flush=True)


def geo_deg(Ra, Rb):
    c = ((Ra @ Rb.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.acos(c.clamp(-1, 1)))


def obj_metrics(B_pr, batch):
    fm = batch['frame_mask']; B_gt = batch['pose_gt']
    m2 = fm[:, 1:] * fm[:, :-1]
    Rp, Rg = B_pr[..., :3, :3], B_gt[..., :3, :3]
    dRp = Rp[:, 1:] @ Rp[:, :-1].transpose(-1, -2); dRg = Rg[:, 1:] @ Rg[:, :-1].transpose(-1, -2)
    rvelo = ((dRp - dRg).abs().sum((-1, -2)) * m2).mean()
    vp = B_pr[:, 1:, :3, 3] - B_pr[:, :-1, :3, 3]; vg = B_gt[:, 1:, :3, 3] - B_gt[:, :-1, :3, 3]
    tvelo = ((vp - vg).abs().sum(-1) * m2).mean()
    dang = geo_deg(dRp, dRg)[m2 > 0]
    # symmetry-aware: S_k = R_gt^T R_gt_symm_k (object-frame symmetry rotations, same for all frames)
    S = B_gt[:, :1, None, :3, :3].transpose(-1, -2) @ batch['pose_gt_symm'][:, :1, :, :3, :3]  # (B,1,N,3,3)
    dRp_s = Rp[:, 1:, None] @ S @ Rp[:, :-1, None].transpose(-1, -2)  # (B,T-1,N,3,3)
    rvelo_sym = (((dRp_s - dRg[:, :, None]).abs().sum((-1, -2)).min(-1)[0]) * m2).mean()
    dang_sym = geo_deg(dRp_s, dRg[:, :, None]).min(-1)[0][m2 > 0]
    symm = batch['pose_gt_symm']  # (B,T,N,4,4)
    rerr = geo_deg(B_pr[:, :, None, :3, :3], symm[..., :3, :3]).min(-1)[0][fm > 0]
    terr = ((B_pr[..., :3, 3] - B_gt[..., :3, 3]).norm(dim=-1) * 100)[fm > 0]
    return {'rvelo': rvelo.item(), 'rvelo_sym': rvelo_sym.item(), 'nsym': float(S.shape[2]),
            'tvelo': tvelo.item(), 'drot_err_list': dang.cpu().numpy(), 'drot_sym_list': dang_sym.cpu().numpy(),
            'rot_err_list': rerr.cpu().numpy(), 'trans_err_list': terr.cpu().numpy()}


def hoi_err(batch, out, B_pr):
    bs, t = batch['frame_mask'].shape
    jidx = [int(x) for x in str(cfg.hoi_joints).split(',')]; cidx = [int(x) for x in str(cfg.hoi_cont_idx).split(',')]
    jp = tr._joints_pred(batch, out).reshape(bs, t, -1, 3)[:, :, jidx]
    jg = batch['smpl_jtrs_gt'].reshape(bs, t, -1, 3)[:, :, jidx]
    dp = jp - B_pr[:, :, None, :3, 3]; dg = jg - batch['pose_gt'][:, :, None, :3, 3]
    cont = (batch['contact_dist_gt'][:, :, cidx] < cfg.cont_mask_thres) & (batch['frame_mask'][..., None] > 0)
    return ((dp - dg).norm(dim=-1) * 100)[cont].cpu().numpy()


res = {split: {v: {} for v in ['input'] + list(CK)} for split in ['train', 'val']}
acc = {split: {v: {'scalars': {}, 'lists': {}} for v in ['input'] + list(CK)} for split in ['train', 'val']}


def add(split, var, d):
    a = acc[split][var]
    for k, v in d.items():
        if k.endswith('_list'):
            a['lists'].setdefault(k[:-5], []).append(v)
        else:
            a['scalars'].setdefault(k, []).append(v)


with torch.no_grad():
    for split, loader, n in [('train', tr.train_dataloader, NT), ('val', tr.val_dataloader, NV)]:
        for i, batch in enumerate(loader):
            if i >= n:
                break
            add(split, 'input', obj_metrics(batch['pose_perturbed'], batch))
            batch0 = batch
            for var, sd in SDS.items():
                # forward_batch scales batch['delta_transl'] in place (trainer.py:609) -> fresh copy per variant
                batch = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch0.items()}
                model.load_state_dict(sd, strict=False)
                out = tr.forward_batch(batch, cfg, model, ret_dict=True)[-1]
                B_pr = tr.abspose_from_relative(batch, cfg, batch['pose_perturbed'], out['rot'], out['trans'])
                terms = tr.extra_losses(batch, out)
                m = obj_metrics(B_pr, batch)
                assert abs(m['rvelo'] - terms['rvelo'].item()) < 1e-4 * max(1, m['rvelo']), 'rvelo mismatch'
                d = {k: v.item() for k, v in terms.items()}
                d.update({k: v for k, v in m.items() if k.endswith('_list')})
                d['hoi_err_list'] = hoi_err(batch, out, B_pr)
                add(split, var, d)
            print(f'{split} batch {i} done', flush=True)

summary = {}
for split in acc:
    summary[split] = {}
    for var, a in acc[split].items():
        s = {k: float(np.mean(v)) for k, v in a['scalars'].items()}
        for k, lst in a['lists'].items():
            x = np.concatenate(lst) if len(lst) else np.zeros(0)
            s[f'{k}_mean'] = float(x.mean()) if x.size else float('nan')
            s[f'{k}_median'] = float(np.median(x)) if x.size else float('nan')
            if k in ('drot_err', 'drot_sym'):
                s[f'{k}_pct_gt30'] = float((x > 30).mean() * 100) if x.size else float('nan')
            s[f'{k}_n'] = int(x.size)
        summary[split][var] = s

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(summary, open(OUT + '.json', 'w'), indent=2)
cols = ['rvelo', 'rvelo_sym', 'nsym', 'drot_sym_mean', 'drot_sym_median', 'drot_sym_pct_gt30', 'tvelo', 'hoi', 'hoi_v', 'drot_err_mean', 'drot_err_median', 'drot_err_pct_gt30',
        'rot_err_mean', 'rot_err_median', 'trans_err_mean', 'hoi_err_mean', 'hoi_err_median', 'hoi_err_n']
with open(OUT + '.md', 'w') as f:
    for split in summary:
        f.write(f'\n## {split}\n\n| variant | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 1) + '\n')
        for var, s in summary[split].items():
            f.write(f'| {var} | ' + ' | '.join(f'{s[c]:.3f}' if c in s else '-' for c in cols) + ' |\n')
print(open(OUT + '.md').read())
print('DIAG OK')
