#!/bin/bash
#SBATCH -J r12_diagbig
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/diagnose_big_%j.out
# CPU, read-only: follow-up of compare_all (11/1): inp_diff in plasticcontainer, large rgba diffs in 4 sequences.
W=/ceph_data/chanse0727/slurm_logs/train_prep/track12_render
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    T=data/behave_train_fresh; B=/data/chanse0727/cari4d_train/render_reordered
    echo === input Date06_Sub07_plasticcontainer
    python $W/diagnose_input.py Date06_Sub07_plasticcontainer \$T/render_track12 \$B \$T/fp_track12 1 2>&1 | grep -v -i warn
    for SEQ in Date01_Sub01_chairwood_lift Date04_Sub05_tablesquare Date04_Sub05_yogamat Date06_Sub07_yogamat; do
      echo === unchanged \$SEQ
      python $W/diagnose_unchanged.py \$SEQ \$T/render_track12 \$B \$T/fp_track12 5 2>&1 | grep -v -i warn
    done
  "
echo "done $(date)"
