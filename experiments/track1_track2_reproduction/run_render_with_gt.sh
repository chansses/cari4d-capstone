#!/bin/bash
#SBATCH --job-name=render_with_gt
#SBATCH --partition=batch_ugrad
#SBATCH --qos=qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/ceph_data/chanse0727/slurm_logs/%x_%j.out
# Usage: sbatch run_render_with_gt.sh <seq> [track1_pkl]
# Renders raw FP | corrected | GT 4-col videos for Track1, Track2, Track1+2.
# track1_pkl defaults to track1_nonocc_smoothing/out/; other seqs' Track1 pkls live in
# experiments/phase1_nonocc_smoothing/data/ (see out_combined/*_v4combined.pkl 'combined_from').

SEQ=${1:-Date03_Sub03_chairblack_lift}
E=experiments/track1_track2_reproduction
T1_PKL=${2:-$E/track1_nonocc_smoothing/out/${SEQ}_all_phase1.pkl}

singularity exec --nv \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/my \
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  /ceph_data/chanse0727/cari4d.sif bash -c "
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    set -e
    python $E/render_raw_vs_new_vs_gt_4col.py --seq $SEQ --label track1 --occ_from_raw \
        --interp_pkl $T1_PKL
    python $E/render_raw_vs_new_vs_gt_4col.py --seq $SEQ --label track2 \
        --interp_pkl $E/track2_hand_attach/out/${SEQ}_all_handattach_v4.pkl
    python $E/render_raw_vs_new_vs_gt_4col.py --seq $SEQ --label track1+2 \
        --interp_pkl $E/out_combined/${SEQ}_all_v4combined.pkl
  "
