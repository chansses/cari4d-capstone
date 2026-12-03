#!/bin/bash
#SBATCH -J lt_smoke_sym
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/logs/smoke_%j.out
# One-shot GPU smoke test of the extra loss terms (trainer_ext.py) on baseline (raw FP) training data.
# Same args as the baseline run (train_full/train_args.sh + render_reordered), new exp dir, no vis/ckpt.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; source $D/train_args.sh
NEWR=/data/chanse0727/cari4d_train/render_reordered; OLDR="render_root=$T/render "; TRAIN_ARGS="${TRAIN_ARGS/"$OLDR"/render_root=$NEWR }"
[[ "$TRAIN_ARGS" == *"render_root=$NEWR "* ]] || { echo 'render_root not replaced'; exit 4; }
TRAIN_ARGS="$TRAIN_ARGS num_workers=4 exp_name=loss_terms_smoke_sym save_dir=/data/chanse0727/cari4d_train vis_every_n_steps=1000000 ckpt_interval=1000000"
EXTRA="w_obj_rvelo=1 w_obj_tvelo=1 w_hoi_rel=1 w_hoi_rvelo=1 hoi_occ_weight=1 obj_rvelo_symm=true smoke_n=8"
echo "host $(hostname) start $(date)"; echo "ARGS $TRAIN_ARGS $EXTRA"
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
  --env ARGS="$TRAIN_ARGS $EXTRA" \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    python experiments/loss_terms/smoke_test.py $ARGS'
RC=$?; echo "done rc=$RC $(date)"; exit $RC
