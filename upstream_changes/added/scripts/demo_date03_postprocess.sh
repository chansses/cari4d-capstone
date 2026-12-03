#!/bin/bash
# Run a Date03 test-set sequence through demo.sh's own Step 1-3/5/6 pattern,
# reusing officially-provided assets instead of recomputing them from scratch:
#   - Hunyuan3D mesh: data/behave-recon-meshes (from nvidia/CARI4D HF repo) -> skips Step 4a/4b
#   - 2D keypoints:   data/behave-test-seqs-packed (OpenPose, from the same HF repo) -> skips Sapiens
#   - Eval GT:        output/gt (from the same HF repo)
# Steps 1-3 (Unidepth/NLF/align) and Step 4c (FoundationPose) still run for real,
# since only chairblack_lift (the bundled demo sequence) has those pre-computed.
#
# Usage: bash scripts/demo_date03_postprocess.sh <seq_name> <kid> <mesh_align_obj>
# Example:
#   bash scripts/demo_date03_postprocess.sh Date03_Sub03_yogamat 0 \
#     data/behave-recon-meshes/behave-seqs/Date03_Sub03_yogamat_t0001.607_k0_rgba/Date03_Sub03_yogamat_t0001.607_k0_rgba_align.obj

set -e

seq_name=$1
kid=$2
mesh_align_obj=$3

video=data/behave_date03_fresh/videos/${seq_name}.${kid}.color.mp4
masks_root=data/behave_date03_fresh/masks_h5
hy3d_root=$(dirname "$(dirname "$mesh_align_obj")")   # meshes-root such that <hy3d_root>/<name>/<name>_align.obj resolves

echo "=== [$(date)] mask packing (env=my) ==="
source /opt/conda/etc/profile.d/conda.sh
conda activate my
for k in 0 1 2 3; do
  python prep/pack_behave_masks.py --masks_raw_dir data/behave_date03_fresh/masks_raw/${seq_name} --kid $k --masks_root ${masks_root}
done

echo "=== [$(date)] Step 1: Unidepth (env=my) ==="
python prep/unidepth_behave.py --cameras ${kid} --data_source behave -o data/behave_date03_fresh/videos/ --video ${video}

echo "=== [$(date)] Step 2: NLF (env=my) ==="
python prep/run_nlf_sepK.py --data_source behave -o data/behave_date03_fresh/nlf-smplh-gender-sepK --masks_root ${masks_root}/ --video ${video}

echo "=== [$(date)] Step 3: align_nlf2unidepth (env=my) ==="
python prep/align_nlf2unidepth.py --data_source behave -o data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth --masks_root ${masks_root} --nlf_path data/behave_date03_fresh/nlf-smplh-gender-sepK --video ${video}

conda deactivate
conda activate hy3d
export LD_LIBRARY_PATH=/opt/conda/envs/hy3d/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
echo "=== [$(date)] Step 4c: FoundationPose tracking, using official Hunyuan3D mesh (env=hy3d) ==="
python prep/fp_hy3d_2dir.py --vis_thres 0.5 --vis_thres2 0.5 --iou_thres2 0.3 --angular_velo 0.1 --occ_frames_allowed 30 --masks_root ${masks_root} --hy3d_root ${hy3d_root} --video ${video} -o data/behave_date03_fresh/fp-hy3d3-unidepth

conda deactivate
conda activate my
echo "=== [$(date)] Step 5: CoCoNet (env=my) ==="
python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
  use_sel_view=True render_video=True identifier=_${seq_name}_postproc viz_gt=False use_intermediate=True data_name=test-only \
  hy3d_meshes_root=${hy3d_root} masks_root=${masks_root}/ \
  fp_root=data/behave_date03_fresh/fp-hy3d3-unidepth nlf_root=data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
  video=${video} cam_id=${kid} outpath=output/coconet

echo "=== [$(date)] Step 6: opt_refineout (env=my), batch_size=64 for <=24GB GPUs ==="
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=${seq_name}_postproc batch_size=64 opt_rot=True \
  opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 opt_smpl_trans=False opt_betas=False \
  pth_file=output/coconet/cari4d-release+step031397_${seq_name}_postproc/${seq_name}.pth \
  video_root=data/behave_date03_fresh/videos/ \
  packed_root=data/behave-test-seqs-packed \
  masks_root=${masks_root}/ \
  hy3d_meshes_root=${hy3d_root} outpath=output/opt

echo "=== [$(date)] ALL DONE: ${seq_name} ==="
