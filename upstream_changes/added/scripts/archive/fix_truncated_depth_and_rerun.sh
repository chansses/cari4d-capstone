#!/bin/bash
# Fix the truncated k1 depth-reg.mp4 for chairwood_lift/chairwood_hand
# (Step1 Unidepth crashed partway through originally), then redo the
# downstream steps that depend on it: Step3 realign (fills in the k1 slot
# that was silently dropped before), Step5 CoCoNet, Step6 opt_refineout.
# Waits for a free GPU among 2..7 (never touches 0 or 1, those stay reserved).
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate my
export PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D
cd /mnt/user2/chanse0727/chanse/CARI4D
LOG=docs/progress_logs/run_logs/date03_fix_truncated_depth.log
echo "=== [$(date)] fix truncated k1 depth-reg + full rerun for chairwood_lift/chairwood_hand ===" > ${LOG}

pick_free_gpu() {
  while true; do
    for g in 2 3 4 5 6 7; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
      if [ "$used" -lt 500 ]; then
        echo $g
        return
      fi
    done
    sleep 20
  done
}

masks_root=data/behave_date03_fresh/masks_h5
hy3d_root=data/behave-recon-meshes/behave-seqs

for seq in Date03_Sub03_chairwood_lift Date03_Sub03_chairwood_hand; do
  gpu=$(pick_free_gpu)
  echo "=== [$(date)] ${seq}: using gpu=${gpu} ===" >> ${LOG}
  export CUDA_VISIBLE_DEVICES=${gpu}

  echo "--- Step1: regenerate k1 depth-reg.mp4 ---" >> ${LOG}
  python prep/unidepth_behave.py --cameras 1 --data_source behave -o data/behave_date03_fresh/videos/ \
    --video data/behave_date03_fresh/videos/${seq}.1.color.mp4 >> ${LOG} 2>&1

  echo "--- Step3: re-align (fills in the k1 slot) ---" >> ${LOG}
  python prep/align_nlf2unidepth.py --data_source behave -o data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
    --masks_root ${masks_root} --nlf_path data/behave_date03_fresh/nlf-smplh-gender-sepK \
    --video data/behave_date03_fresh/videos/${seq}.2.color.mp4 --redo >> ${LOG} 2>&1

  kid=$(python -c "import json; print(json.load(open('splits/selected-views-map.json'))['${seq}'][1])")
  video=data/behave_date03_fresh/videos/${seq}.${kid}.color.mp4

  echo "--- Step5: CoCoNet ---" >> ${LOG}
  python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
    use_sel_view=True render_video=True identifier=_${seq}_postproc viz_gt=False use_intermediate=True data_name=test-only \
    hy3d_meshes_root=${hy3d_root} masks_root=${masks_root}/ \
    fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
    video=${video} cam_id=${kid} outpath=output/coconet >> ${LOG} 2>&1

  echo "--- Step6: opt_refineout ---" >> ${LOG}
  python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=${seq}_postproc batch_size=64 opt_rot=True \
    opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
    pth_file=output/coconet/cari4d-release+step031397_${seq}_postproc/${seq}.pth \
    video_root=data/behave_date03_fresh/videos/ \
    packed_root=data/behave-test-seqs-packed \
    masks_root=${masks_root}/ \
    hy3d_meshes_root=${hy3d_root} outpath=output/opt >> ${LOG} 2>&1

  echo "=== [$(date)] ${seq}: ALL DONE ===" >> ${LOG}
done

echo DONE_TRUNCATED_DEPTH_FIX >> ${LOG}
