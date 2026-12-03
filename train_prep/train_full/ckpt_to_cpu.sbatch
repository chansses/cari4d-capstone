#!/bin/bash
#SBATCH -J ckpt_to_cpu
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/train_full/logs/ckpt_to_cpu_%j.out
singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 --bind /data/chanse0727:/data/chanse0727 --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D --pwd /mnt/user2/chanse0727/chanse/CARI4D --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D /ceph_data/chanse0727/cari4d.sif bash -c \
  "source /opt/conda/etc/profile.d/conda.sh; conda activate my; python /ceph_data/chanse0727/slurm_logs/train_prep/train_full/ckpt_to_cpu.py /data/chanse0727/cari4d_train/cari4d-behave56"
echo "done rc=$? $(date)"
