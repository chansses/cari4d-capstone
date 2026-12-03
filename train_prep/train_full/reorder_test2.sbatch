#!/bin/bash
#SBATCH -J reorder_test
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/train_full/logs/reorder_test2_%j.out
# $1 = mode: reorder SEQ | time SEED
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; R=/data/chanse0727/ceph_moved/CARI4D_data/behave_train_fresh/render; O=/data/chanse0727/cari4d_train/reorder_test
run() { singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 --bind /data/chanse0727:/data/chanse0727 /ceph_data/chanse0727/cari4d.sif bash -c "source /opt/conda/etc/profile.d/conda.sh; conda activate my; $*"; }
echo "node $(hostname) $(date)"
if [ "$1" = reorder ]; then run python $D/h5_layout.py $R/$2_render.h5; run python $D/reorder_h5_v2.py $R/$2_render.h5 $O/$2_render.h5
else run python $D/time_clip_file.py $R/$3_render.h5 $2 8; run python $D/time_clip_file.py $O/$3_render.h5 $2 8; fi
echo "done rc=$? $(date)"
