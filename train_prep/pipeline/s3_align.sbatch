#!/bin/bash
#SBATCH -J p3_align
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/%x_%j.out
# UniDepth -> GT depth (scale/shift), output unidepth-aligned/ (docs/train.md: render h5 uses this depth-reg.mp4)
SEQ=$1; source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh; step_start
run_sif my "python prep/align_monodmap.py --data_source behave --masks_root \$T/masks_h5 -o \$T/unidepth-aligned -v \$T/unidepth/$SEQ.0.color.mp4 > $TMPDIR/al_\$\$.log 2>&1; tr '\r' '\n' < $TMPDIR/al_\$\$.log | grep -v -E 'it/s|s/it|^\s*$' | grep -v -i warn | tail -6; echo tracebacks=\$(grep -c Traceback $TMPDIR/al_\$\$.log)"
for k in 0 1 2 3; do [ -e $TD/unidepth-aligned/$SEQ.$k.time.json ] || ln -s ../videos/$SEQ.$k.time.json $TD/unidepth-aligned/$SEQ.$k.time.json; done
N=$(ls $TD/unidepth-aligned | grep -c "^$SEQ\.[0-3]\.\(depth-reg.mp4\|depth-reg_aligned.pkl\)$"); echo "aligned files=$N (expect 8)"
[ "$N" = 8 ]; step_end $?
