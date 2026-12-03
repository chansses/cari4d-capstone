#!/bin/bash
# Re-create deleted intermediates (videos, masks_raw/h5, unidepth, unidepth-aligned) for sequences whose training
# inputs (render h5, fp, nlf, packed) are already done, so render h5 can be re-made later (e.g. Track1+2 FP).
# Only s1_prep -> s2_unidepth -> s3_align. NLF/FP/render are NOT re-run (NLF would overwrite its params file).
# Sequences one after another (<=1 GPU, <=3 queued jobs), so it can run beside other work.
# Usage: nohup setsid restore_intermediates.sh SEQ1 [SEQ2 ...] &   log: logs/pipeline/restore.log
TP=/ceph_data/chanse0727/slurm_logs/train_prep; P=$TP/pipeline; LOG=$TP/logs/pipeline/restore.log
log() { echo "$(date +%F_%T) $*" >> $LOG; }
sb() { local id n=0
  until id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@" 2>>$LOG.err) && [ -n "$id" ]; do
    n=$((n+1)); [ $n -ge 30 ] && { log "  sbatch failed 30 times: $*"; return 1; }; sleep 120; done; echo $id; }
wait_ok() { local ids=$(IFS=,; echo "$*")
  while [ -n "$(squeue -h -j $ids 2>/dev/null)" ]; do sleep 60; done; sleep 5
  local bad=$(sacct -n -X -P -j $ids -o JobID,State | grep -v '|COMPLETED$')
  [ -z "$bad" ] && return 0; log "  FAILED: $(echo $bad | tr '\n' ' ')"; return 1; }
cd $TP; log "restore start (pid $$): $*"
for SEQ in "$@"; do
  t0=$(date +%s)
  a=$(sb $P/s1_prep.sbatch $SEQ) && b=$(sb --dependency=afterok:$a $P/s2_unidepth.sbatch $SEQ) && c=$(sb --dependency=afterok:$b $P/s3_align.sbatch $SEQ) \
    || { log "=== $SEQ submit failed"; continue; }
  log "=== $SEQ submitted prep=$a unidepth=$b align=$c"
  wait_ok $a $b $c && log "=== $SEQ RESTORED in $(( ($(date +%s)-t0)/60 )) min" || log "=== $SEQ restore STOPPED"
done
log "restore end"
