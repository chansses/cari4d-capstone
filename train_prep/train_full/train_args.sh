# Shared CLI args for the full training run (sourced by check / mem test / train sbatch so they are identical).
# Paper 6.1: AdamW lr 1e-4, effective batch 16 (8xA100 x batch 2). Here: 4x3090 x batch_size 2 x grad_accum 2 = 16.
# grad_ckpt=true: batch 2 without it OOMs on 24GB (job 112528); with it peak 15.7GB, 7.4 s/opt-step on 1 GPU (job 112531). Same math, only recompute.
# LR schedule: accelerate steps the scheduler num_processes times per optimizer step (accelerate 1.9.0 scheduler.py:69-82),
# so with 4 GPUs num_training_steps=SCHED_STEPS ends at SCHED_STEPS/4 optimizer steps (author 8 GPUs: 250000/8=31250 ~ release ckpt step031397).
SCHED_STEPS=${SCHED_STEPS:-125000}   # 125000 -> 31.25k steps (= release config on 8 GPUs); 152000 -> 38k (paper text)
WARMUP=$((SCHED_STEPS * 200 / 250000 / 2 * 2))  # keep author's 25 optimizer-step warmup: 200/8 = 100/4
T=data/behave_train_fresh
TRAIN_ARGS="config=learning/configs/cari4d-release.yml split_file=splits/behave-train-subset56-trainval.json \
  batch_size=2 grad_accum_steps=2 no_wandb=true grad_ckpt=true \
  lr_scheduler.kwargs.num_training_steps=$SCHED_STEPS lr_scheduler.kwargs.num_warmup_steps=$WARMUP \
  render_root=$T/render rgb_root=$T/render packed_root=$T/packed \
  nlf_root=$T/nlf-smplh-gender-sepK-2unidepth-aligned fp_root=$T/fp"
