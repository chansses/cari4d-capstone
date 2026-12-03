#!/bin/bash
#SBATCH -J r12_render
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/render_%j.out
# Same as ../render_h5.sbatch, except:
#   --fp_root fp_track12 (Track1+2 poses, experiments/track_train_data/track_train_seq.py; only 'fp_poses' replaced)
#   -o render_track12     (baseline render/ and render_reordered/ untouched)
#   key-count check (as pipeline/s9_verify.sbatch) decides rc; writes status/{SEQ}.ok or .fail
# Usage: sbatch render_h5_track12.sbatch <SEQ>
SEQ=$1
[ -n "$SEQ" ] || { echo "usage: sbatch render_h5_track12.sbatch <SEQ>"; exit 2; }
W=/ceph_data/chanse0727/slurm_logs/train_prep/track12_render
L=$W/logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 > $L/render_gpu_${SLURM_JOB_ID}.csv &
SMI=$!
D=/data/chanse0727/ceph_moved/CARI4D_data
echo "seq $SEQ host $(hostname) start $(date +%s) $(date)"
rm -f $W/status/$SEQ.ok $W/status/$SEQ.fail
JT=/ceph_data/chanse0727/job_tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $JT  # container /tmp -> Ceph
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
  --env SEQ=$SEQ --env LOGF=$L/render_${SLURM_JOB_ID}_full.log \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    T=data/behave_train_fresh
    mkdir -p $T/render_track12
    rm -f $T/render_track12/${SEQ}_render.*   # partial file from a failed attempt
    python prep/render_fp_nlf.py --data_source behave \
      --nlf_path $T/nlf-smplh-gender-sepK-2unidepth-aligned --fp_root $T/fp_track12 \
      --video $T/unidepth-aligned/$SEQ.0.color.mp4 -o $T/render_track12 --debug > $LOGF 2>&1
    echo "render exit=$? $(date +%s)"
    tr "\r" "\n" < $LOGF | grep -v -E "it/s|s/it|^\s*$" | grep -v Warning | tail -15
    N=$(grep -c Traceback $LOGF); echo "tracebacks=$N"
    grep -A30 -m1 Traceback $LOGF | tail -8
    ls -la $T/render_track12/${SEQ}_render.*
    python - <<PY 2>&1 | grep -v -i warn
import h5py, joblib
seq="$SEQ"; fp=joblib.load(f"$T/fp_track12/{seq}_all.pkl"); n=len(fp["frames"])
f=h5py.File(f"$T/render_track12/{seq}_render.h5","r"); ks=list(f.keys())
pert=sum(k.endswith("_perturb_0") for k in ks); inp=sum(k.endswith("_input") for k in ks); w=sum(k.endswith("_w2c") for k in ks)
print(f"RENDER_CHECK frames {n} perturb {pert} input {inp} w2c {w} expected {4*n} each ->", "OK" if pert==inp==4*n and w==1 else "MISMATCH")
PY
  ' | tee $L/render_${SLURM_JOB_ID}_check.txt
RC=1; grep -q "RENDER_CHECK.*OK" $L/render_${SLURM_JOB_ID}_check.txt && grep -q "tracebacks=0" $L/render_${SLURM_JOB_ID}_check.txt && RC=0
[ $RC = 0 ] && echo $SLURM_JOB_ID > $W/status/$SEQ.ok || echo $SLURM_JOB_ID > $W/status/$SEQ.fail
rm -rf $JT
kill $SMI
echo "done rc=$RC $(date +%s) $(date)"
exit $RC
