#!/bin/bash
#SBATCH --job-name=cari4d_infer_demo
#SBATCH --partition=batch_ugrad
#SBATCH --qos=qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/ceph_data/chanse0727/slurm_logs/%x_%j.out
# Pipeline check: run Step5 (CoCoNet) + Step6 (opt_refineout) + eval with a self-trained checkpoint,
# reusing existing Date03 preprocessing. Same flags as scripts/demo_date03_postprocess.sh Step5/6.
# Usage: sbatch scripts/infer_demo_ckpt_sbatch.sh <seq> <kid> <exp_name> <ckpt_file> <tag>

SEQ=${1:-Date03_Sub03_chairblack_lift}
KID=${2:-2}
EXP=${3:-cari4d-train-demo-bs1}
CKPT=${4:-experiments/cari4d-train-demo-bs1/step000200.pth}
TAG=${5:-demo200}
CK=$(basename $CKPT .pth)

singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env WARP_CACHE_PATH=/ceph_data/chanse0727/warp_cache \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    set -e
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    video=data/behave_date03_fresh/videos/${SEQ}.${KID}.color.mp4
    masks_root=data/behave_date03_fresh/masks_h5
    hy3d_root=data/behave-recon-meshes/behave-seqs

    echo '=== Step 5: CoCoNet with ${CKPT} ==='
    python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
      exp_name=${EXP} ckpt_file=${CKPT} \
      use_sel_view=True render_video=True identifier=_${SEQ}_${TAG} viz_gt=False use_intermediate=True data_name=test-only \
      hy3d_meshes_root=\$hy3d_root masks_root=\$masks_root/ \
      fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
      video=\$video cam_id=${KID} outpath=output/coconet

    echo '=== Step 6: opt_refineout ==='
    python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=${SEQ}_${TAG} batch_size=64 opt_rot=True \
      opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
      pth_file=output/coconet/${EXP}+${CK}_${SEQ}_${TAG}/${SEQ}.pth \
      video_root=data/behave_date03_fresh/videos/ packed_root=data/behave-test-seqs-packed \
      masks_root=\$masks_root/ hy3d_meshes_root=\$hy3d_root outpath=output/opt

    echo '=== Eval: self-trained ckpt ==='
    opt_pth=\$(ls output/opt/${EXP}+${CK}*-hy3d3-${SEQ}_${TAG}/${SEQ}.pth)
    flat=/ceph_data/chanse0727/eval_flat_${TAG}_${SEQ}
    mkdir -p \$flat && ln -sf \$(realpath \$opt_pth) \$flat/${SEQ}.pth
    python tools/eval_normalize.py split_file=splits/eval_single/eval_chairblack_lift_single.json \
      result_dir=\$flat hy3d_meshes_root=\$hy3d_root

    echo '=== Eval: released ckpt (same seq, for comparison) ==='
    ref=/ceph_data/chanse0727/eval_flat_release_${SEQ}
    mkdir -p \$ref && ln -sf /ceph_data/chanse0727/eval_flat_62/${SEQ}.pth \$ref/${SEQ}.pth
    python tools/eval_normalize.py split_file=splits/eval_single/eval_chairblack_lift_single.json \
      result_dir=\$ref hy3d_meshes_root=\$hy3d_root
  "
