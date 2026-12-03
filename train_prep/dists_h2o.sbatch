#!/bin/bash
#SBATCH -J dists_h2o
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/dists_h2o_%j.out
# Adds 'dists_h2o' (GT hand/body joint -> object surface distances, (T,52)) to packed/{SEQ}_GT-packed.pkl in place
# via prep/render_dmap_human.py (docs/train.md). Skips if the key already exists. Original packed pkl is in the download zip.
# Usage: sbatch dists_h2o.sbatch <SEQ>
# Templates: objects_centered (BEHAVE templates are not centered but fp_behave.py:165 assumes they are; see center_behave_templates.py)
SEQ=$1
[ -n "$SEQ" ] || { echo "usage: sbatch dists_h2o.sbatch <SEQ>"; exit 2; }
echo "seq $SEQ host $(hostname) start $(date +%s) $(date)"
JT=/ceph_data/chanse0727/job_tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $JT  # container /tmp -> Ceph (node /tmp filled up; FP writes /tmp/<uuid>.obj)
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --bind $JT:/tmp \
  --bind /data/chanse0727/ceph_moved/CARI4D_data/behave_gt_objects/objects_centered:/home/xianghuix/datasets/behave/objects \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env PYTHONUNBUFFERED=1 \
  --env SEQ=$SEQ \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    T=data/behave_train_fresh
    # official BEHAVE packed has no extrinsics/intrinsics -> wrapper injects calib w2c in memory (see its docstring)
    python /ceph_data/chanse0727/slurm_logs/train_prep/render_dmap_human_behave.py --data_source behave --masks_root $T/masks_h5 \
      --video $T/unidepth-aligned/$SEQ.0.color.mp4 --packed_root $T/packed -o $T/fp 2>&1 \
      | tr "\r" "\n" | grep -v -E "it/s|s/it|^\s*$|Warning"
    python -c "
import joblib, numpy as np
d=joblib.load(\"$T/packed/$SEQ\"+\"_GT-packed.pkl\")
assert \"dists_h2o\" in d, \"dists_h2o missing\"
assert \"extrinsics\" not in d and \"intrinsics\" not in d, \"injected keys leaked into packed file\"
import glob, trimesh
tf=glob.glob(\"/home/xianghuix/datasets/behave/objects/\"+\"$SEQ\".split(\"_\")[2]+\"/*.obj\")
for f in tf: print(\"template\", f, \"vertex mean\", trimesh.load(f, process=False).vertices.mean(0).round(4))
x=d[\"dists_h2o\"]; print(\"dists_h2o\", x.shape, x.dtype, \"frames\", len(d[\"frames\"]), \"keys\", sorted(d))
# pytorch3d knn_points returns SQUARED distances -> stored value is m^2; sqrt for meters
m=np.sqrt(x[0])  # stored shape (1,T,52) -> (T,52)
print(\"stored (m^2): min %.6f  median %.6f  max %.6f\" % (x.min(), np.median(x), x.max()))
print(\"sqrt  (m)  : min %.4f  median %.4f  max %.4f\" % (m.min(), np.median(m), m.max()))
print(\"frames with any joint <2cm (contact-ish): %d / %d\" % ((m.min(1)<0.02).sum(), len(m)))
"
  '
RC=$?
rm -rf $JT
echo "done rc=$RC $(date +%s) $(date)"
exit $RC
