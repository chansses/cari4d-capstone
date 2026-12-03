#!/bin/bash
#SBATCH -J time_h5read
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/train_full/logs/time_h5read_%j.out
singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 --bind /data/chanse0727:/data/chanse0727 \
  /ceph_data/chanse0727/cari4d.sif bash -c "source /opt/conda/etc/profile.d/conda.sh; conda activate my; \
  python /ceph_data/chanse0727/slurm_logs/train_prep/train_full/time_h5read.py /data/chanse0727/ceph_moved/CARI4D_data/behave_train_fresh/render $1"
echo "done rc=$? $(hostname) $(date)"
