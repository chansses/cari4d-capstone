#!/bin/bash
#SBATCH -J inspect_pcc
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track_post_coconet/logs/inspect_%j.out
singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  /ceph_data/chanse0727/cari4d.sif bash -c "source /opt/conda/etc/profile.d/conda.sh; conda activate my; python experiments/track_post_coconet/inspect_inputs.py"
