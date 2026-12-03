#!/bin/bash
#SBATCH -J postcc_video
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track_post_coconet/logs/render_videos_%j.out
# Qualitative comparison: orig | baseline front | postCC front | postCC side, for the 6 seqs.
# Reuses experiments/track1_track2_reproduction/render_baseline_vs_v4_withCoCoNet_4col.py unchanged
# (panels cut from each Step6 run's own +step003000.mp4 render; orig frame matched by VideoController timestamps).
echo "host $(hostname) start $(date)"
singularity exec \
  --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
  --bind /data/chanse0727:/data/chanse0727 \
  --bind /ceph_data/chanse0727/repos/CARI4D:/mnt/user2/chanse0727/chanse/CARI4D \
  --pwd /mnt/user2/chanse0727/chanse/CARI4D \
  --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
  /ceph_data/chanse0727/cari4d.sif bash -c '
    source /opt/conda/etc/profile.d/conda.sh
    conda activate my
    E=experiments/track_post_coconet
    R=experiments/track1_track2_reproduction/render_baseline_vs_v4_withCoCoNet_4col.py
    fail=0
    for sk in Date03_Sub03_chairblack_lift:2 Date03_Sub04_chairwood_lift:0 Date03_Sub03_tablesquare_lift:0 \
              Date03_Sub04_monitor_move:2 Date03_Sub05_suitcase:2 Date03_Sub05_yogamat:2; do
      seq=${sk%:*}; kid=${sk#*:}
      if [ $seq = Date03_Sub03_chairblack_lift ]; then
        B=$(ls $E/out_step6_baseline/*-hy3d3-${seq}_baseline/${seq}+step003000.mp4)
      else
        B=output/opt/cari4d-release+step031397_${seq}_postproc-hy3d3-${seq}_postproc/${seq}+step003000.mp4
      fi
      N=$E/out_step6/step6_input-hy3d3-${seq}_postcc
      echo "######## $seq k$kid  baseline=$B"
      python $R --baseline_video $B --new_video $N/${seq}+step003000.mp4 --new_pth $N/${seq}.pth \
        --orig_video data/behave_date03_fresh/videos/${seq}.${kid}.color.mp4 \
        --out $E/videos/${seq}_baseline_vs_postCC_4col.mp4 \
        && echo "==== $seq VIDEO OK" || { echo "==== $seq VIDEO FAILED"; fail=$((fail+1)); }
    done
    echo "failed=$fail"; [ $fail = 0 ]
  '
RC=$?
echo "done rc=$RC $(date)"
exit $RC
