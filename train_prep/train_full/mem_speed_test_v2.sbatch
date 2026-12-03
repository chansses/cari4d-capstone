#!/bin/bash
#SBATCH -J train_memtest2
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/train_full/logs/memtest2_%j.out
# v2: same as mem_speed_test.sbatch but grad_ckpt=true (v1 job 112528 OOM at 24GB with batch 2, grad_ckpt off).
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; source $D/train_args.sh
TRAIN_ARGS="$TRAIN_ARGS split_file=splits/train-1seq-check.json exp_name=mem-speed-test save_dir=/data/chanse0727/cari4d_train grad_ckpt=true"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > $D/logs/memtest2_gpu_${SLURM_JOB_ID}.csv &
SMI=$!
echo "host $(hostname) start $(date)"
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
  --env TRAIN_ARGS="$TRAIN_ARGS" \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    timeout 12m accelerate launch --num_processes=1 --mixed_precision=no learning/training/trainer.py $TRAIN_ARGS' 2>&1 \
  | grep -v -i -E "warn|InterCap template" | while IFS= read -r line; do echo "$(date +%s) $line"; done
RC=${PIPESTATUS[0]}; kill $SMI
echo "done rc=$RC (124 = 12m timeout, expected) $(date)"
echo "peak GPU memory (MiB): $(cut -d, -f2 $D/logs/memtest2_gpu_${SLURM_JOB_ID}.csv | grep -o '[0-9]*' | sort -n | tail -1)"
