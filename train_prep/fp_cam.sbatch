#!/bin/bash
#SBATCH -J fp_cam
# v4 (10/9): runs fp_filter_2dir_wrap3.py (wrap2 + FP frame range ends at GT last frame; Date04_Sub05_monitor job 111629_0 crashed on a frame past the last mask)
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/fp_cam_%A_%a.out
# Training-data FoundationPose for ONE camera of one sequence (camera = SLURM_ARRAY_TASK_ID).
# Usage: sbatch --array=0-3 fp_cam.sbatch <SEQ>      (then merge_fp.py via --dependency=afterok)
# Why per camera: fp_filter_2dir.py runs all 4 cameras as 4 processes on one GPU -> OOM on 24GB 3090 (job 109313).
# fp_behave.py:get_template_file hardcodes /home/xianghuix/datasets/behave/objects -> served via singularity bind.
SEQ=$1
K=${SLURM_ARRAY_TASK_ID}
[ -n "$SEQ" ] && [ -n "$K" ] || { echo "usage: sbatch --array=0-3 fp_cam.sbatch <SEQ>"; exit 2; }
L=/ceph_data/chanse0727/slurm_logs/train_prep/logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 > $L/fp_gpu_${SLURM_ARRAY_JOB_ID}_${K}.csv &
SMI=$!
echo "seq $SEQ cam $K host $(hostname) start $(date +%s) $(date)"
JT=/ceph_data/chanse0727/job_tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $JT  # container /tmp -> Ceph (node /tmp filled up; FP writes /tmp/<uuid>.obj)
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --bind $JT:/tmp \
  --bind /data/chanse0727/ceph_moved/CARI4D_data/behave_gt_objects/objects_centered:/home/xianghuix/datasets/behave/objects \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/hy3d \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  --env SEQ=$SEQ --env K=$K --env LOGF=$L/fp_cam_${SLURM_ARRAY_JOB_ID}_${K}_full.log \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate hy3d
    export LD_LIBRARY_PATH=/opt/conda/envs/hy3d/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
    T=data/behave_train_fresh
    O=$T/fp
    mkdir -p $O
    python /ceph_data/chanse0727/slurm_logs/train_prep/fp_filter_2dir_wrap3.py --data_source behave --cameras $K \
      --vis_thres 0.5 --vis_thres2 0.5 --iou_thres2 0.3 --angular_velo 0.1 --occ_frames_allowed 30 \
      --masks_root $T/masks_h5 --video $T/unidepth-aligned/$SEQ.0.color.mp4 -o $O > $LOGF 2>&1
    echo "fp exit=$? $(date +%s)"
    tr "\r" "\n" < $LOGF | grep -v -E "it/s|s/it|^\s*$" | grep -v Warning | tail -12
    N=$(grep -c Traceback $LOGF); echo "tracebacks=$N"
    grep -A30 -m1 Traceback $LOGF | tail -6
    ls -la $O/${SEQ}_*k${K}*
    # fp_filter_2dir.py swallows exceptions (exit 0) -> fail the array task explicitly so the merge dependency does not fire
    # output name is {seq}_{start:06d}-{end:06d}_k{K}.pkl (behave_video.py:135), not _all_k{K}
    [ "$N" = 0 ] && ls $O/${SEQ}_[0-9]*-[0-9]*_k${K}.pkl >/dev/null
  '
RC=$?
rm -rf $JT
kill $SMI
echo "done rc=$RC $(date +%s) $(date)"
exit $RC
