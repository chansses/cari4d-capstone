#!/bin/bash
#SBATCH -J midcheck
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/midcheck/logs/midcheck_%j.out
# Mid-training check of a self-trained ckpt (training paused meanwhile).
#   step5 CKPT TAG SEQ:KID [SEQ:KID ...]  -> CoCoNet (Step5) with CKPT, flags identical to scripts/infer_demo_ckpt_sbatch.sh Step5
#                                            (= scripts/demo_date03_postprocess.sh Step5 + exp_name/ckpt_file)
#   eval  CKPT TAG                         -> experiments/midcheck/eval_midcheck.py TAG <ckpt name>
MODE=$1; CKPT=$2; TAG=$3; shift 3
echo "host $(hostname) start $(date)  $MODE $CKPT $TAG $*"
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
    MODE=$1; CKPT=$2; TAG=$3; shift 3; fail=0
    if [ $MODE = step5 ]; then
      for sk in "$@"; do SEQ=${sk%:*}; KID=${sk#*:}
        video=data/behave_date03_fresh/videos/${SEQ}.${KID}.color.mp4; masks_root=data/behave_date03_fresh/masks_h5; hy3d_root=data/behave-recon-meshes/behave-seqs
        echo "######## $SEQ k$KID Step5 $(date)"
        python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
          exp_name=cari4d-behave56 ckpt_file=$CKPT \
          use_sel_view=True render_video=True identifier=_${SEQ}_${TAG} viz_gt=False use_intermediate=True data_name=test-only \
          hy3d_meshes_root=$hy3d_root masks_root=$masks_root/ \
          fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
          video=$video cam_id=$KID outpath=output/coconet \
          && echo "==== $SEQ STEP5 OK $(date)" || { echo "==== $SEQ STEP5 FAILED $(date)"; fail=$((fail+1)); }
      done
    else
      python experiments/midcheck/eval_midcheck.py $TAG $(basename $CKPT .pth) || fail=1
    fi
    echo "failed=$fail"; [ $fail = 0 ]
  ' bash $MODE $CKPT $TAG "$@"
RC=$?; echo "done rc=$RC $(date)"; exit $RC
