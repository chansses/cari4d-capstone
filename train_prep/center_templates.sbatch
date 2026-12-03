#!/bin/bash
#SBATCH -J center_tmpl
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/center_tmpl_%j.out
# CPU only: write centered copies of BEHAVE GT templates (see center_behave_templates.py docstring)
G=/data/chanse0727/ceph_moved/CARI4D_data/behave_gt_objects
echo "start $(date)"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python /ceph_data/chanse0727/slurm_logs/train_prep/center_behave_templates.py $G/objects $G/objects_centered
  "
RC=$?
echo "done rc=$RC $(date)"
exit $RC
