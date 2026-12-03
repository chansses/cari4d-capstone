#!/bin/bash
#SBATCH -J inspect_h5
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/inspect/inspect_%j.out
# CPU, read-only: render h5 -> PNG grid. Usage: sbatch inspect_render.sbatch <SEQ> [n_frames] [cams]
SEQ=$1; NF=${2:-3}; CAMS=${3:-0,1,2,3}
source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh
run_sif my "python $TP/inspect_render_h5.py \$T/render/${SEQ}_render.h5 $TP/logs/inspect/${SEQ}_inputs.png $NF $CAMS 2>&1 | grep -v -i warn"
step_end $?
