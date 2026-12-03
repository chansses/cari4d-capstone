#!/bin/bash
#SBATCH -J r12_diag
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/diagnose_%j.out
# CPU, read-only: diagnose_unchanged.py for one SEQ (render_track12 vs baseline render_reordered).
# Usage: sbatch [--dependency=afterok:JOB] diagnose.sbatch <SEQ> [stride]
SEQ=$1; STRIDE=${2:-5}
W=/ceph_data/chanse0727/slurm_logs/train_prep/track12_render
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    T=data/behave_train_fresh
    python $W/diagnose_unchanged.py $SEQ \$T/render_track12 /data/chanse0727/cari4d_train/render_reordered \$T/fp_track12 $STRIDE 2>&1 | grep -v -i warn
  "
echo "done $(date)"
