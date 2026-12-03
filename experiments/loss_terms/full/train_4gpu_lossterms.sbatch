#!/bin/bash
# v6 = v5 with --mem 160G -> 210G (v4 112827 cgroup-OOM after 15 h, v5 RSS 113G->147G in 1.5 h; aurora-g1 has 419G, 360G allocated incl. our 160G)
# v4 = v3 with num_workers 8 -> 4 (v3 job 112694 hit the 160G cgroup OOM after 5 h with 4x8 workers, MaxRSS 138G) and RSS in the progress line
# v5 = v4 with render_root -> /data/chanse0727/cari4d_train/render_reordered (same keys, byte-identical values, only on-disk order changed by reorder_h5_v3.py so a clip is a sequential read)
# v3 (10/12): before launch, make the newest ckpt CPU-only (ckpt_to_cpu.py) - trainer torch.load()s it without
#   map_location, so every rank put a copy on cuda:0 -> OOM on resume. Otherwise identical to v2.
# v2 (10/12): data loading from NFS was the bottleneck (cold 96-frame clip read ~13.5s), so num_workers 3 -> 8 per GPU, 32 CPUs.
#SBATCH -J lt_train
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=210G
#SBATCH --time=6-00:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full/logs/train_%j.out
# Full training (paper 6.1 reproduction on the 56-seq BEHAVE subset), 4x3090, effective batch 16. Args: train_args.sh.
# Resumable: trainer.py loads the newest step*.pth in save_dir/exp_name (model+optimizer+scheduler+step), ckpt every 200 steps.
# Usage: SCHED_STEPS=125000 sbatch train_4gpu_v6.sbatch   (normally via launch_train_v6.sh). Full trainer output: logs/train_v6_<jobid>.raw.log
# v2 also: no output pipe (orphaned workers kept the old pipe open) + 30-min stall watchdog.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; source $D/train_args.sh; NUM_WORKERS=${NUM_WORKERS:-4}
NEWR=/data/chanse0727/cari4d_train/render_reordered; OLDR="render_root=$T/render "; TRAIN_ARGS="${TRAIN_ARGS/"$OLDR"/render_root=$NEWR }"; [[ "$TRAIN_ARGS" == *"render_root=$NEWR "* ]] || { echo 'render_root not replaced'; exit 4; }; [ $(ls $NEWR/*_render.h5 | wc -l) -eq 56 ] || { echo 'reordered dir incomplete'; exit 4; }
TRAIN_ARGS="$TRAIN_ARGS num_workers=$NUM_WORKERS exp_name=cari4d-behave56-lossterms w_obj_rvelo=1 w_obj_tvelo=1 w_hoi_rel=0.2 w_hoi_rvelo=0.3 hoi_occ_weight=1 obj_rvelo_symm=true save_dir=/data/chanse0727/cari4d_train"
mkdir -p /data/chanse0727/cari4d_train
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 60 > /ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full/logs/train_gpu_${SLURM_JOB_ID}.csv &
SMI=$!
RAW=/ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full/logs/train_${SLURM_JOB_ID}.raw.log
echo "host $(hostname) start $(date)  SCHED_STEPS=$SCHED_STEPS WARMUP=$WARMUP NUM_WORKERS=$NUM_WORKERS"
echo "existing ckpts: $(ls /data/chanse0727/cari4d_train/cari4d-behave56-lossterms/step*.pth 2>/dev/null | wc -l), newest: $(ls /data/chanse0727/cari4d_train/cari4d-behave56-lossterms/step*.pth 2>/dev/null | tail -1)"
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
    python /ceph_data/chanse0727/slurm_logs/train_prep/train_full/ckpt_to_cpu.py /data/chanse0727/cari4d_train/cari4d-behave56-lossterms || exit 3
    accelerate launch --multi_gpu --num_processes=4 --num_machines=1 --mixed_precision=no \
      experiments/loss_terms/trainer_ext.py $TRAIN_ARGS' > $RAW 2>&1 &
TP=$!
# Watchdog: every 5 min log progress here (timestamped); if the raw log has not changed for 30 min (e.g. the NFS hang of
# 10/12 11:16-13:46 that left the job RUNNING with dead ranks), kill the run so the job ends and the resume job takes over.
STALL=
while kill -0 $TP 2>/dev/null; do
  sleep 300
  echo "$(date +%s) $(date +%T) $(grep "Loss:" $RAW | tail -1) | rss $(ps -u $USER -o rss= | awk "{s+=\$1} END{printf \"%.0fG\", s/1e6}")"
  age=$(( $(date +%s) - $(stat -c %Y $RAW) ))
  if [ $age -gt 1800 ]; then echo "$(date) STALL: raw log unchanged for ${age}s -> killing run"; STALL=1
    kill -TERM $TP; sleep 60; kill -KILL $TP 2>/dev/null; break; fi
done
wait $TP; RC=$?; [ -n "$STALL" ] && RC=99; kill $SMI
grep -E "Traceback|Error|error" $RAW | grep -v -i warn | tail -5
echo "done rc=$RC $(date)  newest ckpt: $(ls /data/chanse0727/cari4d_train/cari4d-behave56-lossterms/step*.pth 2>/dev/null | tail -1)"
exit $RC
