#!/bin/bash
#SBATCH --job-name=cari4d_train_demo
#SBATCH --partition=batch_ugrad
#SBATCH --qos=qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/ceph_data/chanse0727/slurm_logs/%x_%j.out
# Timing/memory probe on train-demo (Date03_Sub03_chairblack_lift): bs=2 for 25 min, then bs=4 for 12 min.
# Every line of trainer output is prefixed with a unix timestamp so step time can be computed.

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 \
    > /ceph_data/chanse0727/slurm_logs/train_demo_gpu_${SLURM_JOB_ID}.csv &
SMI_PID=$!

run() {  # $1 = batch size, $2 = timeout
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
  --env PYTHONUNBUFFERED=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    timeout $2 accelerate launch --num_processes=${NPROC:-1} $( [ "${NPROC:-1}" -gt 1 ] && echo --multi_gpu ) --mixed_precision=no learning/training/trainer.py \
      config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
      exp_name=${EXP:-cari4d-train-demo-bs$1} batch_size=$1 no_wandb=true grad_ckpt=true grad_accum_steps=${ACCUM:-1} lr_scheduler.kwargs.num_training_steps=${NTRAIN:-250000} lr_scheduler.kwargs.num_warmup_steps=${NWARM:-200} \
      render_root=data/train/render rgb_root=data/train/render packed_root=data/train/packed \
      nlf_root=data/train/nlf fp_root=data/train/fp
  " 2>&1 | while IFS= read -r line; do echo "$(date +%s) bs$1 $line"; done
}

# bs=2 OOMs on 24GB 3090 (job 108572, DINOv2 encoder in first forward) -> probe bs=1
run ${BS:-1} ${DUR:-20m}
kill $SMI_PID
