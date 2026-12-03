#!/bin/bash
#SBATCH -J lt_cmp
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/logs/compare_%j.out
# CPU only (cpus-per-task=1). Compare short loss-terms run 122192 vs baseline/track12 over same opt steps.
echo "host $(hostname) start $(date)"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env MPLCONFIGDIR=/ceph_data/chanse0727/home_cache/.cache/mpl \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python experiments/loss_terms/compare_short.py
  '
RC=$?; echo "done rc=$RC $(date)"; exit $RC
