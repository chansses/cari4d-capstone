#!/bin/bash
#SBATCH -J r12_check
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/check_data_%j.out
# train_full/check_data.sbatch with render_root -> render_track12_reordered (exits 4 if not replaced or dir has != 56 h5).
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; source $D/train_args.sh
NEWR=/data/chanse0727/cari4d_train/render_track12_reordered; OLDR="render_root=$T/render "; TRAIN_ARGS="${TRAIN_ARGS/"$OLDR"/render_root=$NEWR }"; [[ "$TRAIN_ARGS" == *"render_root=$NEWR "* ]] || { echo 'render_root not replaced'; exit 4; }; [ $(ls $NEWR/*_render.h5 | wc -l) -eq 56 ] || { echo 'reordered dir incomplete'; exit 4; }
echo "host $(hostname) start $(date)"
echo "TRAIN_ARGS: $TRAIN_ARGS"
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env WARP_CACHE_PATH=/ceph_data/chanse0727/warp_cache \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env TRAIN_ARGS="$TRAIN_ARGS" \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python /ceph_data/chanse0727/slurm_logs/train_prep/train_full/check_train_data.py $TRAIN_ARGS 2>&1 | grep -v -i -E "warn|InterCap template|it/s\]|s/it\]"
    exit ${PIPESTATUS[0]}'
RC=$?; echo "done rc=$RC $(date)"; exit $RC
