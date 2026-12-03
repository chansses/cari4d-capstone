#!/bin/bash
# Submit the whole training-data pipeline for one sequence as a Slurm dependency chain (runs on the master: sbatch only).
# Usage: submit_seq.sh <SEQ> [AFTER_JOBID]   AFTER_JOBID: start only after that job ends (afterany) -> sequences run one at a time.
# GPU use stays <= 2 at once: (unidepth || nlf), then single GPU steps, FP array %2, then (dists || render).
# --kill-on-invalid-dep=yes: if a step fails, the rest of this chain is cancelled (so a following sequence still starts).
set -e
SEQ=$1; AFTER=$2
TP=/ceph_data/chanse0727/slurm_logs/train_prep; P=$TP/pipeline
S="sbatch --parsable --kill-on-invalid-dep=yes"
cd $TP
j1=$($S ${AFTER:+--dependency=afterany:$AFTER} $P/s1_prep.sbatch $SEQ)
j2=$($S --dependency=afterok:$j1 $P/s2_unidepth.sbatch $SEQ)
j4=$($S --dependency=afterok:$j1 $P/s4_nlf.sbatch $SEQ)
j3=$($S --dependency=afterok:$j2 $P/s3_align.sbatch $SEQ)
j5=$($S --dependency=afterok:$j3:$j4 $P/s5_nlf2depth.sbatch $SEQ)
j6=$($S --dependency=afterok:$j5 --array=0-3%2 $TP/fp_cam.sbatch $SEQ)
j7=$($S --dependency=afterok:$j6 $TP/merge_fp.sbatch $SEQ)
j8=$($S --dependency=afterok:$j7 $TP/dists_h2o.sbatch $SEQ)
j9=$($S --dependency=afterok:$j7 $TP/render_h5.sbatch $SEQ)
j10=$($S --dependency=afterok:$j8:$j9 $P/s9_verify.sbatch $SEQ)
echo "$(date +%F_%T) $SEQ prep=$j1 unidepth=$j2 nlf=$j4 align=$j3 nlf2depth=$j5 fp=$j6 merge=$j7 dists=$j8 render=$j9 verify=$j10" | tee -a $TP/logs/pipeline/submitted.txt
echo "LAST=$j10"
