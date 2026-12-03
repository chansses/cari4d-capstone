#!/bin/bash
#SBATCH -J scanfp
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/loss_spike_analysis/logs/scan_%j.out
# CPU only (11/6 policy: cpus-per-task=1). Log-only loss spike analysis of baseline + track12 training runs.
echo "host $(hostname) start $(date)"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env MPLCONFIGDIR=/ceph_data/chanse0727/home_cache/.cache/mpl \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python experiments/loss_spike_analysis/scan_fp_track12.py
  '
RC=$?; echo "done rc=$RC $(date)"; exit $RC
