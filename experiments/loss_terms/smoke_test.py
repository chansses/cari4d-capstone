"""Smoke test for ExtTrainer extra losses on real training batches (1 GPU, no ckpt, no vis).
For N batches: base loss + each extra term (weight 1 via CLI), per-term grad norm (autograd.grad), finiteness,
contact-frame fraction; then a real backward + optimizer step.
Usage: python experiments/loss_terms/smoke_test.py <TRAIN_ARGS> w_obj_rvelo=1 w_obj_tvelo=1 w_hoi_rel=1 w_hoi_rvelo=1 smoke_n=8
"""
import sys, os
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'experiments', 'loss_terms'))
import numpy as np, torch
from omegaconf import OmegaConf
from trainer_ext import ExtTrainer, get_config

N = int(OmegaConf.from_cli().get('smoke_n', 8))
cli = [a for a in sys.argv[1:] if not a.startswith('smoke_n=')]
sys.argv = [sys.argv[0]] + cli
cfg = get_config()
tr = ExtTrainer(cfg)
model = tr.model; model.train()
params = [p for p in model.parameters() if p.requires_grad]


def gnorm(x):
    if not torch.is_tensor(x) or not x.requires_grad:
        return 0.
    g = torch.autograd.grad(x, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((gi.float() ** 2).sum() for gi in g if gi is not None)))


rows = []
for i, batch in enumerate(tr.train_dataloader):
    if i >= N:
        break
    base, loss_r, loss_t, _ = super(ExtTrainer, tr).forward_step(batch, cfg, model)
    terms = tr.extra_losses(batch, tr._last_out)
    cidx = [int(x) for x in str(cfg.hoi_cont_idx).split(',')]
    cont = (batch['contact_dist_gt'][:, :, cidx] < cfg.cont_mask_thres).float() * batch['frame_mask'][..., None]
    row = {'i': i, 'base': float(base), 'g_base': gnorm(base),
           'frame_mask_mean': float(batch['frame_mask'].mean()), 'contact_frac': float(cont.mean()),
           'vis_mean': float(batch['visibility'].mean())}
    for k, v in terms.items():
        row[k] = float(v); row['g_' + k] = gnorm(v)
        assert torch.isfinite(v), f'non-finite {k}'
    total = base + sum(terms.values())
    total.backward()
    gn = float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params if p.grad is not None)))
    row['g_total_backward'] = gn
    assert np.isfinite(gn)
    tr.optimizer.step(); tr.optimizer.zero_grad()
    rows.append(row)
    print('SMOKE', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

keys = [k for k in rows[0] if k != 'i']
print('\nSMOKE MEAN', {k: round(float(np.mean([r[k] for r in rows])), 5) for k in keys})
for k in ['rvelo', 'tvelo', 'hoi', 'hoi_v']:
    ratio = np.mean([r['g_' + k] / (r['g_base'] + 1e-12) for r in rows])
    print(f'SMOKE grad ratio {k}/base (weight 1): {ratio:.4f}')
print('SMOKE OK')
