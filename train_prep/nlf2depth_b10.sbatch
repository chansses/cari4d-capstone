#!/bin/bash
#SBATCH -J nlf2depth_b10
# Re-run NLF->depth alignment with num_betas=10 (wrapper align_nlf2unidepth_b10.py); old 16-beta outputs moved to old_betas16/
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/nlf2depth_b10_%j.out
L=/ceph_data/chanse0727/slurm_logs/train_prep/logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 10 > $L/nlf2depth_gpu_$SLURM_JOB_ID.csv &
SMI=$!
echo "host $(hostname) start $(date +%s) $(date)"
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    SEQ=Date01_Sub01_backpack_back
    T=data/behave_train_fresh
    O=$T/nlf-smplh-gender-sepK-2unidepth-aligned
    for k in 0 1 2 3; do [ -e $T/unidepth-aligned/$SEQ.$k.time.json ] || ln -s ../videos/$SEQ.$k.time.json $T/unidepth-aligned/$SEQ.$k.time.json; done
    ls -la $T/unidepth-aligned | grep time.json
    python /ceph_data/chanse0727/slurm_logs/train_prep/align_nlf2unidepth_b10.py --data_source behave -o $O --masks_root $T/masks_h5 --nlf_path $T/nlf-smplh-gender-sepK --video $T/unidepth-aligned/$SEQ.0.color.mp4 > /tmp/n2d_$$.log 2>&1
    echo "align exit=$? $(date +%s)"
    tr "\r" "\n" < /tmp/n2d_$$.log | grep -v -E "it/s|s/it|^\s*$" | grep -v "z is too small" | tail -15
    echo "tracebacks=$(grep -c Traceback /tmp/n2d_$$.log) z_too_small=$(grep -c "z is too small" /tmp/n2d_$$.log)"
    grep -A4 -m1 Traceback /tmp/n2d_$$.log
    ls -la $O
    python -c "
import joblib, numpy as np
a=joblib.load(\"$T/nlf-smplh-gender-sepK/$SEQ\"+\"_params.pkl\")
b=joblib.load(\"$O/$SEQ\"+\"_params.pkl\")
print(\"keys:\", list(b.keys()), \"kids:\", b[\"kids\"], \"frames:\", len(b[\"frames\"]), b[\"frames\"][0], \"...\", b[\"frames\"][-1])
for k in (\"poses\",\"betas\",\"transls\",\"center_pts\"): print(k, b[k].shape)
assert b[\"betas\"].shape[-1]==10, \"betas not 10\"
za=a[\"transls\"][:,:,2]; zb=b[\"transls\"][:,:,2]
print(\"transl z NLF  mean per cam:\", np.round(za.mean(0),3))
print(\"transl z aligned mean per cam:\", np.round(zb.mean(0),3))
d=np.linalg.norm(b[\"transls\"]-a[\"transls\"],axis=-1)
print(\"|aligned-NLF| transl change (m) mean per cam:\", np.round(d.mean(0),3), \"max:\", np.round(d.max(0),3))
"
  '
kill $SMI
echo "done $(date +%s) $(date)"
