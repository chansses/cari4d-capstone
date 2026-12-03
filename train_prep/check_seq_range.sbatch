#!/bin/bash
#SBATCH -J seq_range
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/inspect/seq_range_%j.out
# CPU, read-only: frame ranges of packed GT / raw masks / video for the given sequences
source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh
run_sif my "python $TP/check_seq_range.py $* 2>&1 | grep -v -i warn"
step_end $?
