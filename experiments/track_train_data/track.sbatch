#!/bin/bash
#SBATCH -J track12
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track_train_data/logs/track_%j.out
# CPU only: Track1+2 on training FP (track_train_seq.py) then raw-vs-track check against GT (verify_track.py).
# Usage: sbatch track.sbatch SEQ [SEQ ...]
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
    set -o pipefail; fail=0
    for SEQ in "$@"; do
      echo "######## $SEQ $(date)"
      python experiments/track_train_data/track_train_seq.py $SEQ 2>&1 | grep -v -i warn \
        && python experiments/track_train_data/verify_track.py $SEQ 2>&1 | grep -v -i warn \
        && echo "==== $SEQ OK $(date)" || { echo "==== $SEQ FAILED $(date)"; fail=$((fail+1)); }
    done
    echo "failed=$fail"; [ $fail = 0 ]
  ' bash "$@"
RC=$?; echo "done rc=$RC $(date)"; exit $RC
