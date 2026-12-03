# Skip-CoCoNet Ablation — Date03_Sub03_chairblack_lift

Baseline: `output/viz/cari4d-release+step031397_postproc+Date03_Sub03_chairblack_lift_it1.mp4` (kid=2)

## Result vs real GT (`output/gt/Date03_Sub03_chairblack_lift.pth`), n=1344/1416 matched frames

| metric | WITH CoCoNet (original) | SKIP CoCoNet (ablation) |
|---|---|---|
| human position `smpl_t`, mean | 0.0410 m | 0.0880 m |
| human position `smpl_t`, max | 0.1386 m | 0.2135 m |
| human global orient diff, mean | 6.3 deg | 7.0 deg |
| human global orient diff, max | 23.9 deg | 23.0 deg |
| object position `pose_abs[:3,3]`, mean | 0.1012 m | 0.1429 m |
| object position `pose_abs[:3,3]`, max | 0.2771 m | **1.1676 m** |

Conclusion: skipping CoCoNet roughly doubles human position error and produces a large object-tracking outlier (max object error 1.17m vs 0.28m). Rotation is comparable either way. CoCoNet contributes meaningfully.

## Files

**Original (with CoCoNet)**
- Step5 (CoCoNet) input/output: `output/coconet/cari4d-release+step031397_postproc/Date03_Sub03_chairblack_lift.pth`
- Step6 (final optimized) result: `output/opt/cari4d-release+step031397_postproc-hy3d3-postproc/Date03_Sub03_chairblack_lift.pth`
- Step6 viz videos: `output/opt/cari4d-release+step031397_postproc-hy3d3-postproc/Date03_Sub03_chairblack_lift+step0*.mp4`
- Step5 viz videos: `output/viz/cari4d-release+step031397_postproc+Date03_Sub03_chairblack_lift_it1*.mp4`

**Ablation (CoCoNet skipped, `pr := in`)**
- Pre-optimization input (`pr:=in` swap): `experiments/skip_coconet_ablation/coconet_skipped/Date03_Sub03_chairblack_lift_postproc/Date03_Sub03_chairblack_lift.pth`
- Step6 (final optimized) result: `experiments/skip_coconet_ablation/output_opt/Date03_Sub03_chairblack_lift_postproc-hy3d3-Date03_Sub03_chairblack_lift_skipCN_postproc/Date03_Sub03_chairblack_lift.pth`
- Step6 viz videos: `experiments/skip_coconet_ablation/output_opt/Date03_Sub03_chairblack_lift_postproc-hy3d3-Date03_Sub03_chairblack_lift_skipCN_postproc/Date03_Sub03_chairblack_lift+step0*.mp4`

## .pth structure (both original and ablation Step6 outputs)

```
gt / in:
  pose_abs      (N, 4, 4)     object pose per frame
  smpl_pose     (N, 156)      SMPL-H pose (with hands)
  smpl_t        (N, 3)        human translation
  betas         (N, 10)
  verts         (N, 6890, 3)
  contact_logits(N, 2)
  frames        list[str]     e.g. 'Date03_Sub03_chairblack_lift/t0003.000'

pr (Step6 optimizer output):
  pose_abs      (N, 4, 4)
  smpl_pose     (N, 72)       SMPL pose WITHOUT hands (24 joints x 3) - differs from gt/in!
  smpl_t        (N, 3)
  betas         (N, 10)
  contact_logits(N, 2)
  optimizer/scheduler: None (cleared at save time)
  train_state   TrainState(epoch=0, step=3001, best_val=None)
  pth_file      str, records the source input path
  frames        list[str]
```

## Official eval_normalize.py results (align2gt=True)

- WITH CoCoNet JSON: `results/ablation_2026-08/eval_chairblack_lift_single+cari4d-release+step031397_postproc-hy3d3-postproc_original_withCoCoNet-align2gt+20260813-063949.json`
- SKIP CoCoNet JSON: `results/ablation_2026-08/eval_chairblack_lift_single+Date03_Sub03_chairblack_lift_postproc-hy3d3-Date03_Sub03_chairblack_lift_skipCN_postproc_skipCoCoNet_ablation-align2gt+20260813-064035.json`

| Metric | WITH CoCoNet | SKIP CoCoNet |
|---|---|---|
| rot | 0.2633 (15.09°) | 0.2600 (14.90°) |
| transl | 0.0790 | 0.1339 |
| mpjpe | 0.0394 | 0.0382 |
| v2v | 0.0658 | 0.0614 |
| mpjae | 0.2590 (14.84°) | 0.2551 (14.62°) |
| smpl_t | 0.0411 | 0.0422 |
| cd_obj (object chamfer) | 0.1170 | 0.1596 |
| fscore_obj | 0.1026 | 0.0908 |
| acc_ot (object accel/jitter) | 0.0044 | 0.0206 |
| jitter_ot (object jitter) | 0.0043 | 0.0222 |
