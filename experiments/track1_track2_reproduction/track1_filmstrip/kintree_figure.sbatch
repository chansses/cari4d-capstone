#!/bin/bash
#SBATCH -J kin_fig
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track1_track2_reproduction/track1_filmstrip/kin_%j.out
# CPU only. Usage: sbatch kintree_figure.sbatch [make_kintree_figure.py args]
echo "host $(hostname) start $(date) $*"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python experiments/track1_track2_reproduction/track1_filmstrip/make_kintree_figure.py "$@"
  ' bash "$@"
RC=$?; echo "done rc=$RC $(date)"; exit $RC
