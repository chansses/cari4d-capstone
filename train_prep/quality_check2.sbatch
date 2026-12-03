#!/bin/bash
#SBATCH -J quality_chk2
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/quality_check2_%j.out
# CPU only, read-only: first-frame FP rotation error + grouping of flipped frames (ours vs author demo); 5 render video frames
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh; conda activate my
    C=/ceph_data/chanse0727/slurm_logs/train_prep/check_fp_firstframe.py; CAL=data/behave_date02_fresh/calibs
    python $C Date01_Sub01_backpack_back data/behave_train_fresh/fp data/behave_train_fresh/packed $CAL 2>&1 | grep -v -i warn
    python $C Date03_Sub03_chairblack_lift data/train/fp data/train/packed $CAL 2>&1 | grep -v -i warn
    python -c "
import imageio, os
src=\"data/behave_train_fresh/render/Date01_Sub01_backpack_back_render.mp4\"; out=\"/ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/1cdfda8c-9389-48bd-b55e-92fc4296e67a/scratchpad/render_frames\"; os.makedirs(out, exist_ok=True)
r=imageio.get_reader(src); n=r.count_frames(); print(\"frames\", n)
for i in [0,5,10,15,n-1]:
    f=r.get_data(i); imageio.imwrite(f\"{out}/frame_{i:02d}.png\", f); print(\"saved\", i, f.shape)
" 2>&1 | grep -v -i warn
  '
echo "done rc=$? $(date)"
