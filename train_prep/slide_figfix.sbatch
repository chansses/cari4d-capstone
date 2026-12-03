#!/bin/bash
#SBATCH -J slide_figfix
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/inspect/slide_figfix_%j.out
# CPU, read-only: 4 figures for the progress slides (make_slide_figs_fix.py)
source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh
run_sif my "python $TP/make_slide_figs_fix.py /ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/1cdfda8c-9389-48bd-b55e-92fc4296e67a/scratchpad/figs 2>&1 | grep -v -i warn"
step_end $?
