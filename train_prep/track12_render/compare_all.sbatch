#!/bin/bash
#SBATCH -J r12_cmpall
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/compare_all_%j.out
# CPU, read-only: compare_render.py over the 56 sequences (render_track12 vs baseline render_reordered).
# Usage: sbatch compare_all.sbatch <worker index> <number of workers> [stride]
# One result per sequence: logs/compare_all/<SEQ>.out. MISMATCH alone is not a failure: see the 10/29 noise diagnosis.
I=$1; N=$2; STRIDE=${3:-5}
W=/ceph_data/chanse0727/slurm_logs/train_prep/track12_render
mkdir -p $W/logs/compare_all
echo "node $(hostname) $(date) worker $I/$N"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    T=data/behave_train_fresh
    for SEQ in \$(awk -v i=$I -v n=$N 'NF && (NR % n == i)' $W/seqs56.txt); do
      python $W/compare_render.py \$SEQ \$T/render_track12 /data/chanse0727/cari4d_train/render_reordered \$T/fp_track12 $STRIDE 2>&1 | grep -v -i warn > $W/logs/compare_all/\$SEQ.out
    done
  "
echo "done $(date)"
