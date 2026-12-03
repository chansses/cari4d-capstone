#!/bin/bash
# v6: train job + FIVE chained auto-resume jobs (afternotok) - v5 had three, not enough if OOM restarts recur.
# Usage: launch_train_v6.sh <SCHED_STEPS: 125000 (31.25k steps, release config)>
set -e
[ -n "$1" ] || { echo "usage: launch_train_v6.sh <SCHED_STEPS>"; exit 2; }
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full
a=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 $D/train_4gpu_v6.sbatch); ids=$a; p=$a
for i in 1 2 3 4 5; do p=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 --dependency=afternotok:$p $D/train_4gpu_v6.sbatch); ids="$ids $p"; done
echo "$(date +%F_%T) v6 SCHED_STEPS=$1 train=$a resume=${ids#$a }" | tee -a $D/logs/launch.log
