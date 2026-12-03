#!/bin/bash
#SBATCH -J lt_61_eval
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/final_eval61_lossterms/logs/eval_%j.out
# Collect the 61 Step6 outputs of run_seqs.sbatch into eval_flat/ (symlinks) and evaluate them in one run, same as the
# released-ckpt baseline (eval_flat_62 -> results/final_62seqs/selected-views-62seqs+eval_flat_62-align2gt+*.json).
echo "host $(hostname) start $(date)"
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env HF_HUB_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    D=experiments/final_eval61_lossterms; flat=$D/eval_flat_lossterms; mkdir -p $flat; n=0
    for SEQ in $(cat $D/seqs61.txt); do
      p=$(ls output/opt/cari4d-behave56-lossterms+step031219*-hy3d3-${SEQ}_lossterms_31k/${SEQ}.pth 2>/dev/null | head -1)
      if [ -z "$p" ]; then echo "MISSING $SEQ"; continue; fi
      ln -sfn $(realpath $p) $flat/${SEQ}.pth; n=$((n+1))
    done
    echo "linked $n / 61"
    python tools/eval_normalize.py split_file=splits/selected-views-62seqs.json result_dir=$flat \
      align2gt=True hy3d_meshes_root=data/behave-recon-meshes/behave-seqs
  '
RC=$?; echo "done rc=$RC $(date)"; exit $RC
