# v4 vs v5 vs baseline — full pipeline comparison, all 6 sequences

Method: baseline = original pipeline (CoCoNet/Step5 included, raw FoundationPose input). v4/v5 = Track1(savgol) + Track2(hand_attach v4 or v5) combined, Step5 bypassed (existing baseline Step5's `in` dict reused for contact_logits/human pose, `pose_abs` overridden), fed straight into Step6 (3000-step optimization). v4 always blends pre/post occlusion-anchor transforms; v5 switches to picking the single more-reliable anchor side when pre/post disagree by >90°.

All metrics via `tools/eval_normalize.py` (align2gt=True) against real GT (`output/gt/{seq}.pth`), plus `acc_or_deg`/`jitter_or_deg` via `experiments/rot_smoothness_metrics/metrics.py`. v4 numbers computed fresh just now; baseline/v5 numbers are the already-verified figures from earlier tonight.

## Per-sequence 3-way table

### chairblack_lift
| metric | baseline | v4 | v5 |
|---|---|---|---|
| rot° | 15.09 | 5.82 | 5.83 |
| transl | 0.079 | 0.219 | 0.219 |
| acc_ot | 0.0044 | 0.0070 | 0.0070 |
| jitter_ot | 0.0043 | 0.0048 | 0.0048 |
| cd_obj | 0.117 | 0.234 | 0.234 |
| acc_or° | 7.36 | 1.97 | 1.97 |
| jitter_or° | 10.41 | 1.83 | 1.83 |

v4 == v5 (no >90° disagreement segment in this sequence, exactly as expected).

### chairwood_lift
| metric | baseline | v4 | v5 |
|---|---|---|---|
| rot° | 15.27 | 12.55 | 13.07 |
| transl | 0.087 | 0.148 | 0.144 |
| acc_ot | 0.0067 | 0.0091 | 0.0089 |
| jitter_ot | 0.0081 | 0.0084 | 0.0083 |
| cd_obj | 0.073 | 0.138 | 0.122 |
| acc_or° | 11.29 | 6.24 | 6.62 |
| jitter_or° | 17.27 | 8.16 | 8.94 |

v4 and v5 close but not identical — both beat baseline on rotation, both lose on transl/shape.

### tablesquare_lift — v4 clearly beats v5 here
| metric | baseline | v4 | v5 |
|---|---|---|---|
| rot° | 8.19 | **11.46** | **20.10** |
| transl | 0.071 | 0.121 | 0.164 |
| acc_ot | 0.0083 | 0.0150 | 0.0151 |
| jitter_ot | 0.0116 | 0.0164 | 0.0164 |
| cd_obj | 0.112 | 0.145 | 0.182 |
| acc_or° | 10.17 | 2.26 | 2.27 |
| jitter_or° | 16.04 | 2.67 | 2.66 |

Smoothness (acc_or/jitter_or) is nearly identical between v4 and v5, but rotation accuracy diverges sharply (11.46° vs 20.10°) and cd_obj/transl are also both better under v4. This means v5's ">90° disagreement -> pick the smaller-contact-distance side" rule picked the worse side for whichever segment(s) triggered it here — the contact-distance heuristic is not a reliable proxy for correctness in this case, unlike in monitor_move where it worked. Neither v4 nor v5 beats baseline's rot (8.19°) on this sequence either way.

### monitor_move
| metric | baseline | v4 | v5 |
|---|---|---|---|
| rot° | 43.85 | 46.95 | 46.94 |
| transl | 0.119 | 0.182 | 0.221 |
| acc_ot | 0.0174 | 0.0259 | 0.0259 |
| jitter_ot | 0.0216 | 0.0283 | 0.0281 |
| cd_obj | 0.116 | 0.202 | 0.250 |
| acc_or° | 22.28 | 15.00 | 14.66 |
| jitter_or° | 32.71 | 20.46 | 19.58 |

v4 ≈ v5 in aggregate rot (46.95 vs 46.94) despite the single-frame fix (frame 1086: v4=37.3° blended vs v5=23.0° single-side-picked — v5 is locally better exactly as designed) — the fixed segment is too small a fraction of the sequence to move the aggregate. v4 shows meaningfully better transl (0.182 vs 0.221) and cd_obj (0.202 vs 0.250) than v5 here — the reverse of what you'd expect if v5 were a strict improvement.

### suitcase
| metric | baseline | v4 | v5 |
|---|---|---|---|
| rot° | 104.03 | 97.96 | 96.36 |
| transl | 0.097 | 0.116 | 0.113 |
| acc_ot | 0.0247 | 0.0177 | 0.0166 |
| jitter_ot | 0.0405 | 0.0259 | 0.0240 |
| cd_obj | 0.113 | 0.128 | 0.127 |
| acc_or° | 37.43 | 24.26 | 24.69 |
| jitter_or° | 62.16 | 39.62 | 40.60 |

v4 and v5 nearly identical; both similar to baseline on rot (known rotational-ambiguity ceiling for this object), both clearly smoother than baseline.

### yogamat
| metric | baseline | v4 | v5 |
|---|---|---|---|
| rot° | 19.71 | 17.68 | 17.09 |
| transl | 0.082 | 0.109 | 0.117 |
| acc_ot | 0.0049 | 0.0094 | 0.0097 |
| jitter_ot | 0.0032 | 0.0064 | 0.0067 |
| cd_obj | 0.115 | 0.163 | 0.177 |
| acc_or° | 57.09 | 46.10 | 45.57 |
| jitter_or° | 101.31 | 81.23 | 79.86 |

v4 and v5 close; v4 slightly better on transl/cd_obj, v5 slightly better on rot/smoothness — a wash, both still very rough in absolute terms (known symmetric-object ceiling).

## Spot-check (verification, not just trusting the aggregate)

- chairblack_lift frame 270 (inside occlusion segment [256:301]): GT angular error 36.96° — consistent with the aggregate rot=5.82° being pulled down by ~1300 well-tracked non-occluded frames while occlusion-segment frames still carry higher error.
- monitor_move frame 1086 (the exact frame used to verify the v5 fix earlier tonight): v4 gives 37.30° vs the previously-confirmed v5 value of 23.0° — this is the expected v4/v5 divergence (v4 blends, v5 picks the better single side at this segment), not a bug; it independently confirms this v4 pull is genuinely v4-flavored data, not an accidental v5/baseline mixup.
- Confirmed via the .pth's own recorded pth_file field that tablesquare_lift's v4 input traces to no_step5/Date03_Sub03_tablesquare_lift_combined_v4 (not the v5 folder) — the v4-vs-v5 divergence there is real, not a data-pipeline mixup.

## Bottom line

v4 is not uniformly worse than v5, contrary to what "v5 fixes a v4 bug" might suggest. v5's threshold-based side-picking is a real, GT-verified win for the specific case it was designed around (monitor_move's 137.5°-disagreement segment, locally: 55.7°→23.0°) but is a net loss in aggregate for tablesquare_lift, and roughly a wash for chairwood_lift/suitcase/yogamat. Both v4 and v5 share the same broader pattern versus baseline across all 6 sequences: rotation smoothness improves everywhere, rotation accuracy improves on chairblack/chairwood/yogamat and not on tablesquare/monitor_move/suitcase, and translation + object-shape-match (cd_obj) get worse on every single sequence versus baseline. Neither v4 nor v5 is a blanket win — the choice between them is itself sequence-dependent, on top of the already-known v4/v5-vs-baseline tradeoff.
