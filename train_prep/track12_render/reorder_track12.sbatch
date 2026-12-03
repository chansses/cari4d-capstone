#!/bin/bash
#SBATCH -J r12_reorder
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=4-00:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/reorder_%j.out
# reorder_all.sbatch with the Track1+2 render as input: reorder_h5_v3.py into /data/chanse0727/cari4d_train/render_track12_reordered.
# $1 = worker index, $2 = number of workers: handles every $2-th of the 56 sequences (sorted), skipping finished ones.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; W=/ceph_data/chanse0727/slurm_logs/train_prep/track12_render
R=/data/chanse0727/ceph_moved/CARI4D_data/behave_train_fresh/render_track12
O=/data/chanse0727/cari4d_train/render_track12_reordered
mkdir -p $O
echo "node $(hostname) $(date) worker $1/$2"
ls $R | grep '_render.h5$' | sort | awk -v i=$1 -v n=$2 'NR % n == i' > $W/logs/reorder_list_$1.txt
singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 --bind /data/chanse0727:/data/chanse0727 /ceph_data/chanse0727/cari4d.sif bash -c "
source /opt/conda/etc/profile.d/conda.sh; conda activate my; rc=0
for fn in \$(cat $W/logs/reorder_list_$1.txt); do python $D/reorder_h5_v3.py $R/\$fn $O/\$fn || { echo FAIL \$fn; rc=1; }; done; exit \$rc"
echo "done rc=$? $(date)"
