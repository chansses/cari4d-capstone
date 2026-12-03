#!/bin/bash
#SBATCH -J prepost_video
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -o /ceph_data/chanse0727/repos/CARI4D/experiments/track_post_coconet/logs/render_videos_v2_%j.out
# Original | Baseline | Track->CoCoNet | CoCoNet->Track (front views), 6 seqs; plus preCC vs postCC metric table.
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
    python $E/make_pre_post_table.py > /dev/null && echo "==== TABLE OK"
    fail=0
    for sk in Date03_Sub03_chairblack_lift:2 Date03_Sub04_chairwood_lift:0 Date03_Sub03_tablesquare_lift:0 \
              Date03_Sub04_monitor_move:2 Date03_Sub05_suitcase:2 Date03_Sub05_yogamat:2; do
      seq=${sk%:*}; kid=${sk#*:}
      if [ $seq = Date03_Sub03_chairblack_lift ]; then B=$(ls -d $E/out_step6_baseline/*-hy3d3-${seq}_baseline)
      else B=output/opt/cari4d-release+step031397_${seq}_postproc-hy3d3-${seq}_postproc; fi
      PRE=experiments/track1_track2_reproduction/out_step6_v4_withCoCoNet/cari4d-release+step031397_${seq}_v4_withCoCoNet-hy3d3-${seq}_v4_withCoCoNet
      python $E/render_4col_pre_post.py --seq $seq --kid $kid --baseline_dir $B --precc_dir $PRE \
        --postcc_dir $E/out_step6/step6_input-hy3d3-${seq}_postcc --out $E/videos/${seq}_baseline_preCC_postCC_4col.mp4 \
        && echo "==== $seq VIDEO OK" || { echo "==== $seq VIDEO FAILED"; fail=$((fail+1)); }
    done
    echo "failed=$fail"; [ $fail = 0 ]
  '
RC=$?
echo "done rc=$RC $(date)"
exit $RC
