#!/bin/bash
#SBATCH -J late_gt
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/inspect/late_gt_%j.out
# CPU, read-only: subset-56 sequences whose GT starts late
source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh
run_sif my "python $TP/check_late_gt.py $* 2>&1 | grep -v -i warn"
step_end $?
