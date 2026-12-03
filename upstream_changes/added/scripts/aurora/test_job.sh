#!/bin/bash
#SBATCH --partition=batch_ugrad
#SBATCH --qos=qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/ceph_data/chanse0727/slurm_logs/%x_%j.out

singularity exec --nv \
  --bind /ceph_data/chanse0727/repos/CARI4D:/workspace \
  --bind /data/chanse0727:/data/chanse0727 \
  --env PATH=/opt/conda/envs/my/bin:$PATH \
  /ceph_data/chanse0727/cari4d.sif \
  bash -c "cd /workspace && [여기에 실행 명령]"
