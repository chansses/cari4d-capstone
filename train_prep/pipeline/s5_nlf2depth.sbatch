#!/bin/bash
#SBATCH -J p5_nlf2depth
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/%x_%j.out
# NLF -> unidepth-aligned depth, with num_betas=10 (wrapper; see align_nlf2unidepth_b10.py)
SEQ=$1; source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh; step_start
run_sif my "python $TP/align_nlf2unidepth_b10.py --data_source behave -o \$T/nlf-smplh-gender-sepK-2unidepth-aligned --masks_root \$T/masks_h5 --nlf_path \$T/nlf-smplh-gender-sepK --video \$T/unidepth-aligned/$SEQ.0.color.mp4 > $TMPDIR/n2d_\$\$.log 2>&1; tr '\r' '\n' < $TMPDIR/n2d_\$\$.log | grep -v -E 'it/s|s/it|^\s*$|z is too small' | grep -v -i warn | tail -4; echo tracebacks=\$(grep -c Traceback $TMPDIR/n2d_\$\$.log) z_too_small=\$(grep -c 'z is too small' $TMPDIR/n2d_\$\$.log)
python -c \"
import joblib; b=joblib.load('\$T/nlf-smplh-gender-sepK-2unidepth-aligned/${SEQ}_params.pkl'); print('betas', b['betas'].shape, 'frames', len(b['frames'])); assert b['betas'].shape[-1]==10; assert b['betas'].shape[1]==4, 'not all 4 cameras aligned'
\""
step_end $?
