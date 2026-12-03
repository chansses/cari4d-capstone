"""CoCoNet trainer with extra (opt-in) temporal / hand-object loss terms.

Does NOT modify learning/training/trainer.py: subclasses Trainer and TrainTemporalRefinerConfig.
All new weights default to 0 -> identical loss/gradients to the baseline when not set.

Object pose used for every new term = B_in_cams_interm = abspose_from_relative(...) (delta rot + delta trans),
which is exactly what inference uses (run_horefine.py:415, use_intermediate=True in our Step5 commands)
and what the existing symmetric r/t loss supervises (trainer.py:378).

New terms (each masked by frame_mask, mean over all elements like the original losses):
  A  w_obj_rvelo : |R_pr(t+1) R_pr(t)^T - R_gt(t+1) R_gt(t)^T|_1   (NOT symmetry-safe if the pred switches symmetric
                   solution between frames -> obj_rvelo_symm=true: min_k |R_pr(t+1) S_k R_pr(t)^T - dR_gt|_1, 11/16 diag)
  A' w_obj_tvelo : |dt_pr - dt_gt|_1 on object translation velocity (camera frame, meters)
  B  w_hoi_rel   : on GT-contact frames, |(wrist_pr - t_pr) - (wrist_gt - t_gt)|_1, weighted by
                   1 + hoi_occ_weight * (1 - visibility)
  B' w_hoi_rvelo : on consecutive GT-contact frames, velocity of the above relative offset vs GT
  clip_grad_norm : (existing config field, unused by the original loop) applied if finite.
Usage: python experiments/loss_terms/trainer_ext.py config=... w_obj_rvelo=1.0 ...
"""
import sys, os
sys.path.append(os.getcwd())
from dataclasses import dataclass
import numpy as np
import torch
from omegaconf import OmegaConf
from learning.training.trainer import Trainer
from learning.training.training_config import TrainTemporalRefinerConfig
from lib_smpl import pose72to156


@dataclass
class ExtConfig(TrainTemporalRefinerConfig):
    w_obj_rvelo: float = 0.
    w_obj_tvelo: float = 0.
    w_hoi_rel: float = 0.
    w_hoi_rvelo: float = 0.
    hoi_occ_weight: float = 0.
    obj_rvelo_symm: bool = False   # True: min over object symmetries S_k (from pose_gt_symm), see extra_losses
    hoi_joints: str = '20,21'      # SMPL-H wrists (L, R); predicted hands are flat so finger joints are not used
    hoi_cont_idx: str = '22,38'    # same hand columns of contact_dist_gt as trainer.py:504
    ext_print_every: int = 1


class ExtTrainer(Trainer):
    def forward_batch(self, batch, cfg, model, vis=False, ret_dict=False):
        res = super().forward_batch(batch, cfg, model, vis=vis, ret_dict=True)
        self._last_out = res[-1]
        return res if ret_dict else res[:4]

    def _joints_pred(self, batch, out):
        betas, pred_smpl_pose, _, pred_smpl_t = self.smpl_params_from_pred(batch, out)
        male = batch['is_male'].reshape(-1).bool()
        jts = None
        for mask, model in [(male, self.smpl_male), (~male, self.smpl_female)]:
            idx = mask.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            j = model.get_joints(pose72to156(pred_smpl_pose[idx]), betas[idx], pred_smpl_t[idx])
            if jts is None:
                jts = j.new_zeros((len(male),) + j.shape[1:])
            jts[idx] = j
        return jts

    def extra_losses(self, batch, out):
        cfg = self.cfg
        dev = batch['pose_gt'].device
        zero = torch.zeros((), device=dev)
        terms = {'rvelo': zero, 'tvelo': zero, 'hoi': zero, 'hoi_v': zero}
        if max(cfg.w_obj_rvelo, cfg.w_obj_tvelo, cfg.w_hoi_rel, cfg.w_hoi_rvelo) <= 0:
            return terms
        fm = batch['frame_mask']                       # (B, T)
        B_pr = self.abspose_from_relative(batch, cfg, batch['pose_perturbed'], out['rot'], out['trans'])  # (B,T,4,4)
        B_gt = batch['pose_gt']
        m2 = fm[:, 1:] * fm[:, :-1]                    # (B, T-1)
        if cfg.w_obj_rvelo > 0:
            Rp, Rg = B_pr[..., :3, :3], B_gt[..., :3, :3]
            dRg = Rg[:, 1:] @ Rg[:, :-1].transpose(-1, -2)
            if cfg.obj_rvelo_symm:
                # R_pr(t) may pick a different symmetric solution each frame (invisible for symmetric objects):
                # min_k |R_pr(t+1) S_k R_pr(t)^T - dR_gt|, S_k = R_gt^T R_gt_symm_k (object-frame symmetry rotations)
                S = Rg[:, :1, None].transpose(-1, -2) @ batch['pose_gt_symm'][:, :1, :, :3, :3]   # (B,1,N,3,3)
                dRp = Rp[:, 1:, None] @ S @ Rp[:, :-1, None].transpose(-1, -2)                    # (B,T-1,N,3,3)
                err = (dRp - dRg[:, :, None]).abs().sum((-1, -2)).min(-1)[0]
            else:
                dRp = Rp[:, 1:] @ Rp[:, :-1].transpose(-1, -2)
                err = (dRp - dRg).abs().sum((-1, -2))
            terms['rvelo'] = (err * m2).mean() * cfg.w_obj_rvelo
        if cfg.w_obj_tvelo > 0:
            vp = B_pr[:, 1:, :3, 3] - B_pr[:, :-1, :3, 3]
            vg = B_gt[:, 1:, :3, 3] - B_gt[:, :-1, :3, 3]
            terms['tvelo'] = ((vp - vg).abs().sum(-1) * m2).mean() * cfg.w_obj_tvelo
        if cfg.w_hoi_rel > 0 or cfg.w_hoi_rvelo > 0:
            bs, t = fm.shape
            jidx = [int(x) for x in str(cfg.hoi_joints).split(',')]
            cidx = [int(x) for x in str(cfg.hoi_cont_idx).split(',')]
            jp = self._joints_pred(batch, out).reshape(bs, t, -1, 3)[:, :, jidx]       # (B,T,2,3)
            jg = batch['smpl_jtrs_gt'].reshape(bs, t, -1, 3)[:, :, jidx]
            dp = jp - B_pr[:, :, None, :3, 3]
            dg = jg - B_gt[:, :, None, :3, 3]
            cont = (batch['contact_dist_gt'][:, :, cidx] < cfg.cont_mask_thres).float() * fm[..., None]  # (B,T,2)
            w = 1. + cfg.hoi_occ_weight * (1. - batch['visibility'].reshape(bs, t).clamp(0, 1))[..., None]
            if cfg.w_hoi_rel > 0:
                terms['hoi'] = ((dp - dg).abs().sum(-1) * cont * w).mean() * cfg.w_hoi_rel
            if cfg.w_hoi_rvelo > 0:
                c2 = cont[:, 1:] * cont[:, :-1]
                vp = dp[:, 1:] - dp[:, :-1]; vg = dg[:, 1:] - dg[:, :-1]
                terms['hoi_v'] = ((vp - vg).abs().sum(-1) * c2 * w[:, 1:]).mean() * cfg.w_hoi_rvelo
        return terms

    def forward_step(self, batch, cfg, model, vis=False):
        loss, loss_r, loss_t, loss_acc = super().forward_step(batch, cfg, model, vis=vis)
        terms = self.extra_losses(batch, self._last_out)
        extra = sum(terms.values())
        if self.train_state.step % self.cfg.ext_print_every == 0:
            print(f"ext step {self.train_state.step} " + ', '.join(f'{k}: {v.item():.4f}' for k, v in terms.items())
                  + f", base: {loss.item():.3f}, tot_ext: {(loss + extra).item():.3f}")
        return loss + extra, loss_r, loss_t, loss_acc

    def train(self):
        # optional grad clipping: wrap optimizer.step so the original loop (trainer.py:180-217) is reused unchanged
        if np.isfinite(self.cfg.clip_grad_norm):
            acc, opt, model, max_norm = self.accelerator, self.optimizer, self.model, self.cfg.clip_grad_norm
            orig_step = opt.step

            def step_with_clip(*a, **k):
                if acc.sync_gradients:
                    gn = acc.clip_grad_norm_(model.parameters(), max_norm)
                    if acc.is_main_process and self.train_state.step % 20 == 0:
                        print(f'gradnorm step {self.train_state.step}: {float(gn):.3f}')
                return orig_step(*a, **k)
            opt.step = step_with_clip
        return super().train()


def get_config():
    base = OmegaConf.structured(ExtConfig)
    cli = OmegaConf.from_cli()
    cfg = OmegaConf.merge(base, OmegaConf.load(cli.config)) if 'config' in cli else base
    return OmegaConf.merge(cfg, cli)


if __name__ == '__main__':
    ExtTrainer(get_config()).train()
