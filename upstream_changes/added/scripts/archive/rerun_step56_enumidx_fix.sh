#!/bin/bash
# Rerun Step5 (CoCoNet) + Step6 (opt_refineout) only, for the enum_idx fix.
# Usage: rerun_step56.sh <seq_name> <kid> <gpu>
set -e
seq_name=$1
kid=$2
gpu=$3

source /opt/conda/etc/profile.d/conda.sh
conda activate my
export PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D
cd /mnt/user2/chanse0727/chanse/CARI4D
export CUDA_VISIBLE_DEVICES=${gpu}

video=data/behave_date03_fresh/videos/${seq_name}.${kid}.color.mp4
masks_root=data/behave_date03_fresh/masks_h5
hy3d_root=data/behave-recon-meshes/behave-seqs
LOG=docs/progress_logs/run_logs/date03_${seq_name}_enumidx_fix.log

echo "=== [$(date)] Step 5: CoCoNet (enum_idx fix) for ${seq_name} kid=${kid} gpu=${gpu} ===" > ${LOG}
python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
  use_sel_view=True render_video=True identifier=_${seq_name}_postproc viz_gt=False use_intermediate=True data_name=test-only \
  hy3d_meshes_root=${hy3d_root} masks_root=${masks_root}/ \
  fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
  video=${video} cam_id=${kid} outpath=output/coconet >> ${LOG} 2>&1

echo "=== [$(date)] Step 6: opt_refineout for ${seq_name} ===" >> ${LOG}
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=${seq_name}_postproc batch_size=64 opt_rot=True \
  opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
  pth_file=output/coconet/cari4d-release+step031397_${seq_name}_postproc/${seq_name}.pth \
  video_root=data/behave_date03_fresh/videos/ \
  packed_root=data/behave-test-seqs-packed \
  masks_root=${masks_root}/ \
  hy3d_meshes_root=${hy3d_root} outpath=output/opt >> ${LOG} 2>&1

echo "=== [$(date)] ALL DONE (enum_idx fix): ${seq_name} ===" >> ${LOG}
echo DONE_ENUMIDX_FIX >> ${LOG}
