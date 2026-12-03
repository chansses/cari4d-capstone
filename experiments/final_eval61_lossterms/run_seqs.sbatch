#!/bin/bash
#SBATCH -J lt_61
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/final_eval61_lossterms/logs/run_%j.out
# Full Date03 evaluation of the loss-terms ckpt (rvelo_symm+tvelo+hoi), copied from final_eval61_track12 (original FP input): Step5 (CoCoNet) + Step6 (opt_refineout) per sequence,
# flags identical to scripts/infer_demo_ckpt_sbatch.sh (= scripts/demo_date03_postprocess.sh Step5/6 + exp_name/ckpt_file).
# Resumable: a step is skipped if its output .pth exists .
# A failed sequence is logged and the next one runs.
# Usage: sbatch run_seqs.sbatch LIST_FILE   (one sequence name per line; kid from splits/selected-views-map.json)
LIST=$1
echo "host $(hostname) start $(date) list $LIST"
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
  --env TORCH_CUDA_ARCH_LIST=8.6 \
  --env HF_HUB_OFFLINE=1 \
  --env PYTHONUNBUFFERED=1 \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    EXP=cari4d-behave56-lossterms; CKPT=/data/chanse0727/cari4d_train/cari4d-behave56-lossterms/step031219.pth; CK=step031219; TAG=lossterms_31k
    masks_root=data/behave_date03_fresh/masks_h5; hy3d_root=data/behave-recon-meshes/behave-seqs
    fail=0
    for SEQ in $(cat $1); do
      KID=$(python -c "import json; print(json.load(open(\"splits/selected-views-map.json\"))[\"$SEQ\"][1:])")
      video=data/behave_date03_fresh/videos/${SEQ}.${KID}.color.mp4
      s5=output/coconet/${EXP}+${CK}_${SEQ}_${TAG}/${SEQ}.pth
      echo "######## $SEQ k$KID $(date)"
      if [ -f $s5 ]; then echo "Step5 exists, skip"; else
        python experiments/loss_terms/run_horefine_ext.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
          exp_name=$EXP ckpt_file=$CKPT \
          use_sel_view=True render_video=True identifier=_${SEQ}_${TAG} viz_gt=False use_intermediate=True data_name=test-only \
          hy3d_meshes_root=$hy3d_root masks_root=$masks_root/ \
          fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
          video=$video cam_id=$KID outpath=output/coconet \
          || { echo "==== $SEQ STEP5 FAILED $(date)"; fail=$((fail+1)); continue; }
      fi
      if ls output/opt/${EXP}+${CK}*-hy3d3-${SEQ}_${TAG}/${SEQ}.pth >/dev/null 2>&1; then echo "Step6 exists, skip"; else
        python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=${SEQ}_${TAG} batch_size=64 opt_rot=True \
          opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
          pth_file=$s5 \
          video_root=data/behave_date03_fresh/videos/ packed_root=data/behave-test-seqs-packed \
          masks_root=$masks_root/ hy3d_meshes_root=$hy3d_root outpath=output/opt \
          || { echo "==== $SEQ STEP6 FAILED $(date)"; fail=$((fail+1)); continue; }
      fi
      echo "==== $SEQ OK $(date)"
    done
    echo "failed=$fail"; [ $fail = 0 ]
  ' bash $LIST
RC=$?; echo "done rc=$RC $(date)"; exit $RC
