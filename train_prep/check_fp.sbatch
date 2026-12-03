#!/bin/bash
#SBATCH -J check_fp
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/check_fp_%j.out
# CPU only, read-only: FP poses vs GT per camera, and old(uncentered)@T(c) vs new (check_fp_vs_gt.py)
# Usage: sbatch check_fp.sbatch <SEQ>
SEQ=$1
[ -n "$SEQ" ] || { echo "usage: sbatch check_fp.sbatch <SEQ>"; exit 2; }
echo "seq $SEQ start $(date)"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    T=data/behave_train_fresh
    python /ceph_data/chanse0727/slurm_logs/train_prep/check_fp_vs_gt.py $SEQ \$T/fp \$T/fp/old_uncentered \$T/packed \
      data/behave_date02_fresh/calibs /data/chanse0727/ceph_moved/CARI4D_data/behave_gt_objects/objects 2>&1 | grep -v -i warn
    exit \${PIPESTATUS[0]}
  "
RC=$?
echo "done rc=$RC $(date)"
exit $RC
