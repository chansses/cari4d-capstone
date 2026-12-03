#!/bin/bash
#SBATCH -J base_step6
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track_post_coconet/logs/step6_baseline_%j.out
# Baseline Step6 (FP -> CoCoNet -> Step6) for chairblack_lift only: its original baseline Step6 output is missing on disk; input = output/coconet/..._chairblack_lift_fresh (the same Step5 used by build_postcc_step6_input).
# Same args as the baseline Step6 (scripts/demo_date03_postprocess.sh); only pth_file / save_name / outpath differ.
# One job, sequences run one after another (keeps the MaxSubmitPU=8 slots free for the preprocessing runners).
# Usage: sbatch run_step6.sbatch SEQ [SEQ...]
[ $# -gt 0 ] || { echo "usage: sbatch run_step6.sbatch SEQ..."; exit 2; }
echo "host $(hostname) start $(date)  seqs: $*"
singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env HF_HOME=/ceph_data/chanse0727/hf_cache \
  --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    E=experiments/track_post_coconet
    fail=0
    for seq in "$@"; do
      echo "######## $seq Step6 start $(date)"
      python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 \
        save_name=${seq}_baseline batch_size=64 opt_rot=True opt_trans=True \
        w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 \
        opt_smpl_trans=False opt_betas=False \
        pth_file=output/coconet/cari4d-release+step031397_chairblack_lift_fresh/${seq}.pth \
        video_root=data/behave_date03_fresh/videos/ packed_root=data/behave-test-seqs-packed \
        masks_root=data/behave_date03_fresh/masks_h5/ hy3d_meshes_root=data/behave-recon-meshes/behave-seqs \
        outpath=$E/out_step6_baseline \
        && echo "==== $seq STEP6 OK $(date)" || { echo "==== $seq STEP6 FAILED $(date)"; fail=$((fail+1)); }
    done
    echo "failed=$fail"
    [ $fail = 0 ]
  ' bash "$@"
RC=$?
echo "done rc=$RC $(date)"
exit $RC
