#!/bin/bash
#SBATCH -J postcc_cpu
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track_post_coconet/logs/cpu_chain_%j.out
# Usage: sbatch run_cpu_chain.sbatch SEQ...   (no GPU; hand_attach_v4 falls back to CPU for SMPL FK)
singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c "source /opt/conda/etc/profile.d/conda.sh; conda activate my; experiments/track_post_coconet/run_cpu_chain.sh $*"
