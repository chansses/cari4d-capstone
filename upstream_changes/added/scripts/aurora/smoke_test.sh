#!/bin/bash
#SBATCH --job-name=cari4d_smoke
#SBATCH --partition=batch_ugrad
#SBATCH --qos=qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/ceph_data/chanse0727/slurm_logs/%x_%j.out

ENVNAME=$1   # my 또는 hy3d
EXTRA=""
[ "$ENVNAME" = "hy3d" ] && EXTRA="export LD_LIBRARY_PATH=/opt/conda/envs/hy3d/lib/python3.10/site-packages/torch/lib:\$LD_LIBRARY_PATH"

singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/$ENVNAME \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env MAX_JOBS=4 \
  --env HF_HUB_OFFLINE=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh
    $EXTRA
    conda activate $ENVNAME
    python /ceph_data/chanse0727/repos/CARI4D/scripts/aurora/smoke_test.py $ENVNAME
  "
