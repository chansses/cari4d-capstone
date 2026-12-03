#!/bin/bash
#SBATCH -J train_1seq
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/train_1seq_%j.out
# Connection check: train on the one freshly preprocessed sequence for a few minutes (not for accuracy).
# Same command/options as scripts/train_demo_sbatch.sh, only data paths + split changed.
# Templates: training centers them itself (load_templates_all orig=False -> load_template cent=True), no bind needed.
L=/ceph_data/chanse0727/slurm_logs/train_prep/logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 > $L/train_1seq_gpu_${SLURM_JOB_ID}.csv &
SMI=$!
echo "host $(hostname) start $(date +%s) $(date)"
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
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    T=data/behave_train_fresh
    timeout 15m accelerate launch --num_processes=1 --mixed_precision=no learning/training/trainer.py \
      config=learning/configs/cari4d-release.yml split_file=splits/train-1seq-check.json \
      exp_name=train-1seq-check batch_size=1 no_wandb=true grad_ckpt=true grad_accum_steps=1 \
      lr_scheduler.kwargs.num_training_steps=250000 lr_scheduler.kwargs.num_warmup_steps=200 \
      render_root=\$T/render rgb_root=\$T/render packed_root=\$T/packed \
      nlf_root=\$T/nlf-smplh-gender-sepK-2unidepth-aligned fp_root=\$T/fp
  " 2>&1 | while IFS= read -r line; do echo "$(date +%s) $line"; done
RC=${PIPESTATUS[0]}
kill $SMI
echo "done rc=$RC (124 = stopped by the 15m timeout, expected) $(date +%s) $(date)"
