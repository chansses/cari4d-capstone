#!/bin/bash
# Steps 1-5 of the post-CoCoNet Track experiment for the given sequences (CPU only). Run inside cari4d.sif, env my, from repo root.
E=experiments/track_post_coconet; T=experiments/track1_track2_reproduction
for SEQ in "$@"; do
  echo "################ $SEQ $(date)"
  (
    set -e
    python $E/make_postcc_inputs.py --seq $SEQ
    python $T/fp_occlusion_interp/interpolate_object_pose.py --seq $SEQ --fp_root $E/fp_like \
      --segments_json $T/fp_occlusion_interp/data/${SEQ}_segments.json --out_pkl $E/interp/${SEQ}_all.pkl
    python $T/track1_nonocc_smoothing/smooth_nonocclusion.py --seq $SEQ --interp_pkl $E/interp/${SEQ}_all.pkl \
      --segments_json $T/fp_occlusion_interp/data/${SEQ}_segments.json --out_pkl $E/track1/${SEQ}_all_phase1.pkl \
      --window 7 --polyorder 2 --max_step_deg 20.0
    python $E/run_hand_attach_postcc.py --seq $SEQ --out_dir $E/track2
    python $T/combine_track1_track2.py --track1_pkl $E/track1/${SEQ}_all_phase1.pkl \
      --track2_pkl $E/track2/${SEQ}_all_handattach_postcc.pkl --out_pkl $E/combined/${SEQ}_all.pkl
    python $E/build_postcc_step6_input.py --seq $SEQ --combined_pkl $E/combined/${SEQ}_all.pkl --out_pth $E/step6_input/${SEQ}.pth
  ) && echo "==== $SEQ CHAIN OK" || echo "==== $SEQ CHAIN FAILED"
done
