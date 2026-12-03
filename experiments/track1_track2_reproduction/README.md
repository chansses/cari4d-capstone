# Track 1 + Track 2 reproduction package

Self-contained folder packaging everything needed to reproduce the object
6D-pose jitter/occlusion post-processing pipeline built this session:

- **Track 1** — Savitzky-Golay smoothing for light jitter in *non-occluded*
  frames (object visible, FoundationPose still has small per-frame noise).
- **Track 2** — hand-rigid-attachment for *occluded* segments (object fully
  hidden behind the person; propagates the real tracked hand motion to the
  object instead of interpolating blindly through the gap).

A full narrative writeup of the methodology (why these approaches, what was
tried and rejected, the v1→v5 bug history) is published separately:
- HTML: https://claude.ai/code/artifact/7094bfe7-c139-4b5e-9b02-485aab6cb650
- Notion-paste markdown: https://claude.ai/code/artifact/0a97db34-e44e-4016-bcf5-486c3ee0408c

This README focuses on **how to actually run it**.

## Folder structure

```
track1_track2_reproduction/
├── README.md                        (this file)
├── V4_VS_V5_VS_BASELINE_SUMMARY.md  full metric comparison, all 6 sequences
├── fp_occlusion_interp/             MOVED here (was experiments/fp_occlusion_interp/)
│   ├── detect_occlusion.py          finds occlusion segments -> {seq}_segments.json
│   ├── interpolate_object_pose.py   the OLD B-spline+RotationSpline baseline
│   │                                 (kept for comparison; both tracks below
│   │                                 read its {seq}_all.pkl as their input -
│   │                                 it supplies fp_poses/fp_poses_raw and
│   │                                 which frames are occluded, not the
│   │                                 final answer for occluded frames)
│   └── data/{seq}_all.pkl, {seq}_segments.json  per-sequence inputs
├── track1_nonocc_smoothing/
│   ├── smooth_nonocclusion.py       Track 1 core method
│   └── videos/                      final baseline-vs-Track1 + savgol-vs-spline
│                                     comparison videos, 6 sequences
├── track2_hand_attach/
│   ├── _common.py                   REPO path + load_seq() + motion_metrics(),
│   │                                 factored out of an earlier (rejected)
│   │                                 Transformer experiment script - no
│   │                                 training/Transformer code included
│   ├── hand_attach_v4.py            FINAL CHOICE - use this one (see below)
│   ├── hand_attach_v5.py            kept for reference only, not used (see below)
│   ├── check_rotation_jumps.py      reusable verification: flags any
│   │                                 frame-to-frame rotation step >25deg
│   │                                 near a segment, with GT spot-checks
│   └── videos/                      FP-level preview (raw vs combined_v4/v5),
│                                     6-panel baseline-vs-v4, and v5 4-panel
│                                     comparison videos
├── combine_track1_track2.py         NEW: splices Track1 (non-occluded runs)
│                                     + Track2 (occluded segments) into one
│                                     FP-level pose array
└── build_step5free_input.py         NEW: builds a Step6-ready .pth that
                                      reuses an existing baseline Step5
                                      output's contact/human-pose data
                                      instead of re-running CoCoNet
```

## Why `combine_track1_track2.py` / `build_step5free_input.py` exist

Both scripts encode verified-but-previously-undocumented steps: this session
found (by reading `run_horefine.py` directly) that Step5/CoCoNet's ONLY real
contribution to its pre-refinement `in` output is `contact_logits` — human
pose and object pose in `in` are pure pass-through from Step3 (NLF+Unidepth
alignment) and the FP input. So once one baseline Step5 run exists for a
sequence, you don't need to re-run CoCoNet for every experimental variant of
the object pose — just reuse its `in` dict and swap in a different
`pose_abs`. `build_step5free_input.py` does exactly that.

## Prerequisites (external, NOT included in this folder)

These are assumed to already exist in the repo/data layout:
- `data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth/{seq}_params.pkl` (Step3 NLF output)
- `data/behave_date03_fresh/fp-hy3d3-unidepth/{seq}_all.pkl` (raw FoundationPose output)
- `data/behave-recon-meshes/behave-seqs/{seq}_t*_k*_rgba/*_align.obj` (Hunyuan3D mesh)
- `output/gt/{seq}.pth` (ground truth, for verification only — not needed to just run the pipeline)
- `splits/selected-views-map.json` (camera id per sequence)
- `output/coconet/.../{seq}.pth` — an EXISTING baseline Step5 (`run_horefine.py`) output for the target sequence, needed by `build_step5free_input.py`. If none exists yet, run Step5 once normally first (see `scripts/demo_date03_postprocess.sh`'s Step5 call for the command).
- `lib_smpl/` (repo's own SMPL-H wrapper, used by `hand_attach_v4/v5.py`)

## End-to-end reproduction for one sequence

```bash
SEQ=Date03_Sub03_chairblack_lift
ROOT=experiments/track1_track2_reproduction

# 1. Track 1 - non-occlusion smoothing
python $ROOT/track1_nonocc_smoothing/smooth_nonocclusion.py \
  --seq $SEQ \
  --interp_pkl $ROOT/fp_occlusion_interp/data/${SEQ}_all.pkl \
  --segments_json $ROOT/fp_occlusion_interp/data/${SEQ}_segments.json \
  --out_pkl $ROOT/track1_nonocc_smoothing/out/${SEQ}_all_phase1.pkl \
  --window 7 --polyorder 2 --max_step_deg 20.0

# 2. Track 2 - hand-attach (v4 is the final chosen method; add --out_dir to control output location)
python $ROOT/track2_hand_attach/hand_attach_v4.py --seq $SEQ --out_suffix v4

# 3. Combine (splice Track1 non-occluded runs + Track2 occluded segments)
python $ROOT/combine_track1_track2.py \
  --track1_pkl $ROOT/track1_nonocc_smoothing/out/${SEQ}_all_phase1.pkl \
  --track2_pkl $ROOT/track2_hand_attach/out/${SEQ}_all_handattach_v4.pkl \
  --out_pkl $ROOT/out_combined/${SEQ}_all.pkl

# 4. Build a Step6 input that reuses an existing baseline Step5 run's contact/human data
python $ROOT/build_step5free_input.py \
  --baseline_step5_pth output/coconet/<existing Step5 output dir>/${SEQ}.pth \
  --combined_pkl $ROOT/out_combined/${SEQ}_all.pkl \
  --out_pth $ROOT/out_step5free/${SEQ}.pth

# 5. Step6 optimization (same weights used throughout this session)
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 \
  save_name=${SEQ}_repro batch_size=64 opt_rot=True opt_trans=True \
  w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.03 \
  opt_smpl_trans=False opt_betas=False \
  pth_file=$ROOT/out_step5free/${SEQ}.pth \
  video_root=data/behave_date03_fresh/videos/ \
  packed_root=data/behave-test-seqs-packed \
  masks_root=data/behave_date03_fresh/masks_h5/ \
  hy3d_meshes_root=data/behave-recon-meshes/behave-seqs \
  outpath=$ROOT/out_step6
```

Optional verification after step 2 or after the full chain — check for
anomalous rotation jumps near occlusion boundaries, with GT spot-checks:

```bash
python $ROOT/track2_hand_attach/check_rotation_jumps.py --seq $SEQ --pkl $ROOT/track2_hand_attach/out/${SEQ}_all_handattach_v4.pkl
```

**This exact chain was run end-to-end for `Date03_Sub03_chairblack_lift`
using only the files in this folder** as part of building this package (see
verification note at the bottom).

## v4 vs v5 — FINAL DECISION: v4

`hand_attach_v5.py` differs from v4 in exactly one place: when a segment's
pre-occlusion and post-occlusion anchor transforms disagree by more than 90°
(a real grip-mode change, not anchor noise), v5 picks whichever side has the
better anchor contact distance instead of blending; v4 always blends.

GT-verified result (full detail in `V4_VS_V5_VS_BASELINE_SUMMARY.md`): **v5
is not a strict improvement over v4** — it clearly helps `monitor_move`
(the segment it was designed around) but is a clear net loss on
`tablesquare_lift` (rot error 11.46°→20.10° vs baseline 8.19°), and is
essentially identical to v4 on the other 4 sequences.

**`hand_attach_v4.py` is the confirmed, final choice for Track 2** (not just
a default — this has been decided after reviewing both the GT metrics above
and a separate side-experiment below). `hand_attach_v5.py` remains in this
folder only as a documented, sequence-dependent alternative for reference;
it is not the recommended path going forward.

### Side-experiment considered and rejected: Track 1 via smoothing spline (factor=0.3) instead of Savitzky-Golay

Before finalizing on v4, a variant using `smooth_nonocclusion_spline.py`
(`--smooth_factor 0.3`, lower than the script's default 1.0) for Track 1 —
combined with the same `hand_attach_v4.py` for Track 2 — was tested
end-to-end through Step6 on `Date03_Sub03_chairblack_lift`, since the
factor=1.0 spline result had visibly looked good but showed a "lagging
behind fast motion" artifact on inspection. Lowering the factor to 0.3
removed most of that lag and, on paper, was competitive or better than the
Savitzky-Golay-based v4 pipeline on several official metrics for this one
sequence (rot 5.89° vs 5.82° - essentially tied; transl 0.151 vs 0.219 -
notably better; cd_obj 0.178 vs 0.234 - notably better; acc_ot/jitter_ot
slightly worse than v4).

Despite the competitive numbers, **this was not adopted** — on direct visual
inspection of the rendered comparison video, the Savitzky-Golay-based (v4)
result was judged to track real-world motion more naturally. This is a
reminder that the metric suite here doesn't capture everything relevant
(e.g. no metric here directly penalizes the "anticipatory/lagging" motion
quality that prompted this whole side-test) — GT numbers and visual
inspection are both load-bearing, and this is a case where they didn't fully
agree, and the visual judgment was trusted for the final call. The
spline-factor-0.3 intermediate files from this experiment are not part of
the standard reproduction chain in this folder (they lived under
`out_step5free_splinef03/` / `out_step6/out_step5free_splinef03-*` during
testing) and are not something `run_reproduction.sh` produces by default.

Neither variant is a uniform win over the CoCoNet-included baseline pipeline
either — see `V4_VS_V5_VS_BASELINE_SUMMARY.md`: rotation *smoothness*
(`acc_or_deg`/`jitter_or_deg`) improves on all 6 sequences, but rotation
*accuracy* only improves on 3/6, and translation accuracy + object shape
match (`cd_obj`) get worse on all 6 vs the CoCoNet-included baseline. This is
a real, measured trade-off, not yet resolved — see the summary file for the
per-sequence numbers before deciding whether to apply this to a given
sequence.

## Known limitation this package does NOT fix

Rotation jumps near occlusion-segment *boundaries* (not inside them) were
found in most sequences during this session's verification work — these
sit at/outside where hand-attach actually operates, in Track 1/raw-FP
territory, and are a pre-existing data-quality issue, not something either
track's code introduces. `check_rotation_jumps.py` flags these; fixing them
would mean touching Track 1's outlier-rejection or the raw FP tracking
itself, which is out of scope here.
