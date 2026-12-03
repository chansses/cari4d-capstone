#!/bin/bash
# Submit the training job + three chained auto-resume jobs that starts only if the first ends not-OK (6-day TIMEOUT / failure).
# Usage: launch_train.sh <SCHED_STEPS: 125000 (31.25k steps, release config) | 152000 (38k, paper text)>
set -e
[ -n "$1" ] || { echo "usage: launch_train.sh <SCHED_STEPS>"; exit 2; }
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full
a=$(SCHED_STEPS=$1 sbatch --parsable --export=ALL,SCHED_STEPS=$1 $D/train_4gpu_v3.sbatch)
b=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 --dependency=afternotok:$a $D/train_4gpu_v3.sbatch)
c=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 --dependency=afternotok:$b $D/train_4gpu_v3.sbatch)
d=$(sbatch --parsable --export=ALL,SCHED_STEPS=$1 --dependency=afternotok:$c $D/train_4gpu_v3.sbatch)
echo "$(date +%F_%T) v3 SCHED_STEPS=$1 train=$a resume=$b,$c,$d" | tee -a $D/logs/launch.log
