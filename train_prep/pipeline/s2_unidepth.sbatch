#!/bin/bash
#SBATCH -J p2_unidepth
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/%x_%j.out
SEQ=$1; source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh; step_start
run_sif my "python prep/unidepth_behave.py --data_source behave -o \$T/unidepth/ --video \$T/videos/$SEQ.0.color.mp4 2>&1 | tr '\r' '\n' | grep -v -E 'it/s|s/it|^\s*$' | grep -v -i warn | tail -8"
N=$(ls $TD/unidepth | grep -c "^$SEQ\.[0-3]\.depth-reg.mp4$"); echo "unidepth depth videos=$N (expect 4)"
[ "$N" = 4 ]; step_end $?
