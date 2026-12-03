#!/bin/bash
# Ablation: skip CoCoNet (Step 5) entirely, feed the raw NLF+FP pose straight
# into opt_refineout.py (Step 6 / paper section 3.4's optimization). Reuses an
# ALREADY-COMPUTED Step 5 output only to pull its 'in' (pre-CoCoNet) data - no
# existing pipeline files or outputs are modified; everything this script
# touches lives under experiments/skip_coconet_ablation/.
#
# Usage: bash experiments/skip_coconet_ablation/run_ablation.sh <seq_name> <kid> <step5_pth_path>
# Example:
#   bash experiments/skip_coconet_ablation/run_ablation.sh Date03_Sub03_boxlarge 2 \
#     output/coconet/cari4d-release+step031397_Date03_Sub03_boxlarge_postproc/Date03_Sub03_boxlarge.pth

set -e

seq_name=$1
kid=$2
step5_pth=$3

ROOT_DIR=experiments/skip_coconet_ablation
SKIP_PTH=${ROOT_DIR}/coconet_skipped/${seq_name}_postproc/${seq_name}.pth

source /opt/conda/etc/profile.d/conda.sh
conda activate my
export PYTHONPATH=$(pwd)

echo "=== [$(date)] building pr:=in input from Step5 output (env=my) ==="
python ${ROOT_DIR}/build_skip_coconet_input.py --step5_pth ${step5_pth} --out_pth ${SKIP_PTH}

echo "=== [$(date)] Step 6 (opt_refineout) on the CoCoNet-skipped input (env=my) ==="
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=${seq_name}_skipCN_postproc batch_size=64 opt_rot=True \
  opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
  pth_file=${SKIP_PTH} \
  video_root=data/behave_date03_fresh/videos/ \
  packed_root=data/behave-test-seqs-packed \
  masks_root=data/behave_date03_fresh/masks_h5/ \
  hy3d_meshes_root=data/behave-recon-meshes/behave-seqs outpath=${ROOT_DIR}/output_opt

echo "=== [$(date)] ALL DONE: ${seq_name} (skip-CoCoNet ablation) ==="
