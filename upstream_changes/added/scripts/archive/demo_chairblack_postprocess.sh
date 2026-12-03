#!/bin/bash
# Post-processing pass on the demo's own Date03_Sub03_chairblack_lift sequence:
# reuses the demo bundle's existing Unidepth/NLF/align/Hunyuan3D-mesh/FoundationPose
# outputs and pretrained CoCoNet weights as-is (no Steps 1-4), re-runs CoCoNet (Step 5)
# once for a clean 3-column (no-GT) visualization under a fresh identifier, then runs
# opt_refineout.py (Step 6) - the paper's temporal/contact/penetration-aware optimizer -
# as the jitter/human-occlusion post-processing pass. Mirrors scripts/demo.sh's Step 5+6
# invocations; only the identifier/output paths and viz_gt=False differ.

video=data/cari4d-demo/behave/videos/Date03_Sub03_chairblack_lift.2.color.mp4

set -e

video_prefix=$(basename "$video" | cut -d. -f1)

# Step 5: CoCoNet, same pretrained weights/config as demo.sh, fresh identifier so it
# doesn't hit the "pth already exists, skipping" short-circuit against the demo's own
# cached output, viz_gt=False drops the 4th (ground-truth) column from the comparison video.
python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
  use_sel_view=True render_video=True identifier=_postproc viz_gt=False use_intermediate=True data_name=test-only \
  hy3d_meshes_root=data/cari4d-demo/meshes \
  masks_root=data/cari4d-demo/behave/masks/ \
  fp_root=data/cari4d-demo/behave/fp-hy3d3-unidepth \
  nlf_root=data/cari4d-demo/behave/nlf-smplh-gender-sepK-2unidepth \
  video=${video} cam_id=2 \
  outpath=output/coconet

# Step 6: opt_refineout.py, identical loss weights to demo.sh's Step 6, pointed at the
# Step 5 output above instead of the demo's own cari4d-release+step031397_demo/*.pth.
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=postproc batch_size=192 opt_rot=True \
  opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
  pth_file=output/coconet/cari4d-release+step031397_postproc/${video_prefix}.pth \
  video_root=data/cari4d-demo/behave/videos/ \
  packed_root=data/cari4d-demo/behave/packed \
  masks_root=data/cari4d-demo/behave/masks/ \
  hy3d_meshes_root=data/cari4d-demo/meshes outpath=output/opt
