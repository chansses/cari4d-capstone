#!/bin/bash
# Track 1 + Track 2 end-to-end reproduction, single entry point.
# Only input needed: the sequence/video name. Everything else (camera id,
# mesh path, baseline Step5 output) is auto-derived from the repo's existing
# conventions; if no baseline Step5 (CoCoNet) output exists yet for this
# sequence, this script runs it once automatically before proceeding.
#
# Usage: bash experiments/track1_track2_reproduction/run_reproduction.sh <seq_name>
# Example: bash experiments/track1_track2_reproduction/run_reproduction.sh Date03_Sub03_chairblack_lift
#
# Prerequisites (must already exist, see README.md "Prerequisites"):
#   data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl
#   data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl
#   data/behave-recon-meshes/behave-seqs/{seq}_t*_k*_rgba/*_align.obj
#   data/behave_date03_fresh/videos/{seq}.{kid}.color.mp4
set -e

seq_name=$1
if [ -z "$seq_name" ]; then
  echo "Usage: bash run_reproduction.sh <seq_name>"
  echo "Example: bash run_reproduction.sh Date03_Sub03_chairblack_lift"
  exit 1
fi

# This pipeline needs the ML env (conda, torch, etc.) that only exists inside
# the `cari4d` docker container, not on the host. If we're not already inside
# it, transparently re-invoke this same script inside the container (the repo
# is bind-mounted at the identical path in both places) instead of making the
# user remember to `docker exec` every time.
if [ ! -f /opt/conda/etc/profile.d/conda.sh ]; then
  echo "=== not inside the cari4d container - re-running there ==="
  exec docker exec -w /mnt/user2/chanse0727/chanse/CARI4D cari4d bash "$(readlink -f "${BASH_SOURCE[0]}")" "$@"
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

source /opt/conda/etc/profile.d/conda.sh
conda activate my
export PYTHONPATH=$REPO_ROOT

# Auto-select whichever GPU currently has the least memory used, rather than
# always defaulting to GPU 0 (which may already be busy with someone else's
# job - this caused a CUDA OOM crash mid-run when GPU 0 was occupied).
gpu_id=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
  | sort -t',' -k2 -n | head -1 | cut -d',' -f1 | tr -d ' ')
export CUDA_VISIBLE_DEVICES=$gpu_id
echo "=== using GPU ${gpu_id} (least memory used right now) ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

OUTROOT=experiments/track1_track2_reproduction

kid=$(python3 -c "import json; d=json.load(open('splits/selected-views-map.json')); print(d['${seq_name}'].lstrip('k'))")
video=data/behave_date03_fresh/videos/${seq_name}.${kid}.color.mp4
hy3d_root=data/behave-recon-meshes/behave-seqs
masks_root=data/behave_date03_fresh/masks_h5

echo "=== [${seq_name}] kid=k${kid} video=${video} ==="
[ -f "$video" ] || { echo "ERROR: video not found: $video"; exit 1; }

# --- find or build a baseline Step5 (CoCoNet) output for this sequence ---
# Matched by filename ({seq}.pth), not parent-dir name, since the bundled
# demo sequence's baseline dir has no seq name in it at all
# (output/coconet/cari4d-release+step031397_postproc/).
baseline_step5=$(ls output/coconet/*/${seq_name}.pth 2>/dev/null \
  | grep -v -E 'combined|handattach|phase1|_v4|_v5' | grep 'postproc' | head -1 || true)
if [ -z "$baseline_step5" ]; then
  echo "=== no existing baseline Step5 output found for ${seq_name} - running Step5 once (run_horefine.py) ==="
  python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
    use_sel_view=True render_video=True identifier=_${seq_name}_postproc viz_gt=False use_intermediate=True data_name=test-only \
    hy3d_meshes_root=${hy3d_root} masks_root=${masks_root}/ \
    fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
    video=${video} cam_id=${kid} outpath=output/coconet
  baseline_step5=output/coconet/cari4d-release+step031397_${seq_name}_postproc/${seq_name}.pth
fi
echo "baseline Step5 output: ${baseline_step5}"

mkdir -p ${OUTROOT}/track1_nonocc_smoothing/out ${OUTROOT}/track2_hand_attach/out \
         ${OUTROOT}/out_combined ${OUTROOT}/out_step5free

echo "=== [1/5] Track 1 - non-occlusion smoothing ==="
python ${OUTROOT}/track1_nonocc_smoothing/smooth_nonocclusion.py \
  --seq ${seq_name} \
  --interp_pkl ${OUTROOT}/fp_occlusion_interp/data/${seq_name}_all.pkl \
  --segments_json ${OUTROOT}/fp_occlusion_interp/data/${seq_name}_segments.json \
  --out_pkl ${OUTROOT}/track1_nonocc_smoothing/out/${seq_name}_all_phase1.pkl \
  --window 7 --polyorder 2 --max_step_deg 20.0

echo "=== [2/5] Track 2 - hand-attach (v4) ==="
python ${OUTROOT}/track2_hand_attach/hand_attach_v4.py \
  --seq ${seq_name} --out_suffix v4 --out_dir ${OUTROOT}/track2_hand_attach/out

echo "=== [3/5] combine Track1 + Track2 ==="
python ${OUTROOT}/combine_track1_track2.py \
  --track1_pkl ${OUTROOT}/track1_nonocc_smoothing/out/${seq_name}_all_phase1.pkl \
  --track2_pkl ${OUTROOT}/track2_hand_attach/out/${seq_name}_all_handattach_v4.pkl \
  --out_pkl ${OUTROOT}/out_combined/${seq_name}_all.pkl

echo "=== [4/5] build Step5-free Step6 input (reuses baseline Step5's contact/human data) ==="
python ${OUTROOT}/build_step5free_input.py \
  --baseline_step5_pth ${baseline_step5} \
  --combined_pkl ${OUTROOT}/out_combined/${seq_name}_all.pkl \
  --out_pth ${OUTROOT}/out_step5free/${seq_name}.pth

echo "=== [5/5] Step6 optimization (3000 steps) ==="
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 \
  save_name=${seq_name}_repro batch_size=64 opt_rot=True opt_trans=True \
  w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 \
  opt_smpl_trans=False opt_betas=False \
  pth_file=${OUTROOT}/out_step5free/${seq_name}.pth \
  video_root=data/behave_date03_fresh/videos/ \
  packed_root=data/behave-test-seqs-packed \
  masks_root=${masks_root}/ \
  hy3d_meshes_root=${hy3d_root} \
  outpath=${OUTROOT}/out_step6

echo "=== DONE: ${seq_name} ==="
echo "Final result: ${OUTROOT}/out_step6/out_step5free-hy3d3-${seq_name}_repro/${seq_name}.pth"
echo "(optional) verify: python ${OUTROOT}/track2_hand_attach/check_rotation_jumps.py --seq ${seq_name} --pkl ${OUTROOT}/track2_hand_attach/out/${seq_name}_all_handattach_v4.pkl"
