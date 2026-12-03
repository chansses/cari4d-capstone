#!/bin/bash
# v6: train job + FIVE chained auto-resume jobs (afternotok) - v5 had three, not enough if OOM restarts recur.
# Usage: launch_train_lossterms.sh <SCHED_STEPS: 125000 (31.25k steps, release config)>
set -e
[ -n "$1" ] || { echo "usage: launch_train_lossterms.sh <SCHED_STEPS>"; exit 2; }
D=/ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full
a=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 /ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full/train_4gpu_lossterms.sbatch); ids=$a; p=$a
for i in 1 2 3 4 5; do p=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 --dependency=afternotok:$p /ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full/train_4gpu_lossterms.sbatch); ids="$ids $p"; done
echo "$(date +%F_%T) v6 SCHED_STEPS=$1 train=$a resume=${ids#$a }" | tee -a $D/logs/launch.log
