#!/bin/bash
#SBATCH -J render_h5
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/render_h5_%j.out
# Training render h5 for one sequence via prep/render_fp_nlf.py (docs/train.md:101-107).
# Author-server paths served by bind (no code edits):
#   /home/xianghuix/datasets/behave/objects      <- objects_centered (render template + center, Utils.py/prerender_behave.py)
#   /home/xianghuix/datasets/behave/calibs       <- behave_date02_fresh/calibs (default -d dataset_path)
#   /home/xianghuix/datasets/behave/masks-h5-my  <- behave_train_fresh/masks_h5 (prerender_behave.py:124)
# render_fp_nlf.py swallows exceptions (exit 0) -> success judged by h5 key count.
# Usage: sbatch render_h5.sbatch <SEQ>
SEQ=$1
[ -n "$SEQ" ] || { echo "usage: sbatch render_h5.sbatch <SEQ>"; exit 2; }
L=/ceph_data/chanse0727/slurm_logs/train_prep/logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 > $L/render_gpu_${SLURM_JOB_ID}.csv &
SMI=$!
D=/data/chanse0727/ceph_moved/CARI4D_data
echo "seq $SEQ host $(hostname) start $(date +%s) $(date)"
JT=/ceph_data/chanse0727/job_tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $JT  # container /tmp -> Ceph (node /tmp filled up; FP writes /tmp/<uuid>.obj)
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --bind $JT:/tmp \
  --bind $D/behave_gt_objects/objects_centered:/home/xianghuix/datasets/behave/objects \
  --bind $D/behave_date02_fresh/calibs:/home/xianghuix/datasets/behave/calibs \
  --bind $D/behave_train_fresh/masks_h5:/home/xianghuix/datasets/behave/masks-h5-my \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env PYTHONUNBUFFERED=1 \
  --env SEQ=$SEQ --env LOGF=$L/render_h5_${SLURM_JOB_ID}_full.log \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    T=data/behave_train_fresh
    python prep/render_fp_nlf.py --data_source behave \
      --nlf_path $T/nlf-smplh-gender-sepK-2unidepth-aligned --fp_root $T/fp \
      --video $T/unidepth-aligned/$SEQ.0.color.mp4 -o $T/render --debug > $LOGF 2>&1
    echo "render exit=$? $(date +%s)"
    tr "\r" "\n" < $LOGF | grep -v -E "it/s|s/it|^\s*$" | grep -v Warning | tail -15
    N=$(grep -c Traceback $LOGF); echo "tracebacks=$N"
    grep -A30 -m1 Traceback $LOGF | tail -8
    ls -la $T/render/${SEQ}_render.*
    python -c "
import h5py
f=h5py.File(\"$T/render/${SEQ}_render.h5\",\"r\"); ks=list(f.keys())
pert=[k for k in ks if k.endswith(\"_perturb_0\")]; inp=[k for k in ks if k.endswith(\"_input\")]
print(\"keys total\", len(ks), \"perturb\", len(pert), \"input\", len(inp), \"w2c\", sum(k.endswith(\"_w2c\") for k in ks))
for kk in range(4): print(\" k%d perturb %d input %d\" % (kk, sum(\"_k%d_perturb\"%kk in k for k in pert), sum(\"_k%d_input\"%kk in k for k in inp)))
"
    [ "$N" = 0 ]
  '
RC=$?
rm -rf $JT
kill $SMI
echo "done rc=$RC $(date +%s) $(date)"
exit $RC
