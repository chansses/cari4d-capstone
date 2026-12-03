#!/bin/bash
#SBATCH -J rotsm61
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/final_eval61_rotsmooth/logs/rotsm_%j.out
# CPU only: acc_or/jitter_or for 61 Date03 Step6 outputs, baseline vs Track1+2 retrain.
echo "host $(hostname) start $(date)"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python experiments/final_eval61_rotsmooth/rot_smooth61.py && python experiments/final_eval61_lossterms/compare.py
  '
RC=$?; echo "done rc=$RC $(date)"; exit $RC
