#!/bin/bash
# Generic: wait for a running/already-done Step5 (or run it fresh), then Step6.
# Usage: run_v4_wCC_seq.sh <seq> <kid> <gpu> <skip_step5:0|1>
set -e
cd /mnt/user2/chanse0727/chanse/CARI4D
source /opt/conda/etc/profile.d/conda.sh
conda activate my
seq=$1
kid=$2
gpu=$3
skip_step5=$4
export CUDA_VISIBLE_DEVICES=${gpu}

if [ "$skip_step5" != "1" ]; then
  echo "=== [$(date)] Step5: ${seq} on GPU${gpu} ==="
  python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
    use_sel_view=True render_video=True identifier=_${seq}_v4_withCoCoNet viz_gt=False use_intermediate=True data_name=test-only \
    hy3d_meshes_root=data/behave-recon-meshes/behave-seqs masks_root=data/behave_date03_fresh/masks_h5/ \
    fp_root=/root/phase2_transformer/combined_v4 nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
    video=data/behave_date03_fresh/videos/${seq}.${kid}.color.mp4 cam_id=${kid} outpath=output/coconet
else
  echo "=== [$(date)] waiting for ${seq}'s already-running Step5 ==="
  while [ ! -f output/coconet/cari4d-release+step031397_${seq}_v4_withCoCoNet/${seq}.pth ]; do
    sleep 15
  done
fi

echo "=== [$(date)] Step6: ${seq} on GPU${gpu} ==="
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 \
  save_name=${seq}_v4_withCoCoNet batch_size=64 opt_rot=True opt_trans=True \
  w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 \
  opt_smpl_trans=False opt_betas=False \
  pth_file=output/coconet/cari4d-release+step031397_${seq}_v4_withCoCoNet/${seq}.pth \
  video_root=data/behave_date03_fresh/videos/ packed_root=data/behave-test-seqs-packed \
  masks_root=data/behave_date03_fresh/masks_h5/ hy3d_meshes_root=data/behave-recon-meshes/behave-seqs \
  outpath=experiments/track1_track2_reproduction/out_step6_v4_withCoCoNet
echo "=== [$(date)] DONE: ${seq} ==="
