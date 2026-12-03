#!/bin/bash
#SBATCH -J merge_fp
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/merge_fp_%j.out
# Usage: sbatch --dependency=afterok:<fp_cam array id> merge_fp.sbatch <SEQ>
SEQ=$1
echo "seq $SEQ start $(date)"
JT=/ceph_data/chanse0727/job_tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $JT  # container /tmp -> Ceph (node /tmp filled up; FP writes /tmp/<uuid>.obj)
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --bind $JT:/tmp \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python /ceph_data/chanse0727/slurm_logs/train_prep/merge_fp.py data/behave_train_fresh/fp $SEQ
  "
RC=$?
rm -rf $JT
echo "done rc=$RC $(date)"
exit $RC
