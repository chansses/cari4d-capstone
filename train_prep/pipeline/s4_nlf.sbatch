#!/bin/bash
#SBATCH -J p4_nlf
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/%x_%j.out
SEQ=$1; source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh; step_start
run_sif my "python prep/run_nlf_sepK.py --data_source behave -o \$T/nlf-smplh-gender-sepK --masks_root \$T/masks_h5 --video \$T/videos/$SEQ.0.color.mp4 > $TMPDIR/nlf_\$\$.log 2>&1; tr '\r' '\n' < $TMPDIR/nlf_\$\$.log | grep -v -E 'it/s|s/it|^\s*$' | grep -v -i warn | tail -4; echo tracebacks=\$(grep -c Traceback $TMPDIR/nlf_\$\$.log)"
[ -f $TD/nlf-smplh-gender-sepK/${SEQ}_params.pkl ]; R=$?; echo "nlf params exists: $([ $R = 0 ] && echo yes || echo NO)"; step_end $R
