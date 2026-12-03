#!/bin/bash
# Re-run the tail of the pipeline for one sequence after a fix (runs beside the runners).
# Usage: fix_seq.sh <SEQ> <stage...>   stages in order, from: nlf2depth render verify
#   e.g. fix_seq.sh Date04_Sub05_backpack nlf2depth render verify ;  fix_seq.sh Date04_Sub05_boxlarge verify
# render = dists_h2o (skips itself if packed already has dists_h2o) + render_h5. Log: logs/pipeline/fix.log
TP=/ceph_data/chanse0727/slurm_logs/train_prep; P=$TP/pipeline; LOG=$TP/logs/pipeline/fix.log
log() { echo "$(date +%F_%T) $*" >> $LOG; }
sb() { local id n=0
  until id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@" 2>>$LOG.err) && [ -n "$id" ]; do
    n=$((n+1)); [ $n -ge 30 ] && { log "  sbatch failed 30 times: $*"; return 1; }; sleep 120; done; echo $id; }
wait_ok() { local ids=$(IFS=,; echo "$*")
  while [ -n "$(squeue -h -j $ids 2>/dev/null)" ]; do sleep 60; done; sleep 5
  local bad=$(sacct -n -X -P -j $ids -o JobID,State | grep -v '|COMPLETED$')
  [ -z "$bad" ] && return 0; log "  FAILED: $(echo $bad | tr '\n' ' ')"; return 1; }
SEQ=$1; shift; cd $TP; log "=== fix $SEQ: $* (pid $$)"
for st in "$@"; do
  case $st in
    nlf2depth) ids=$(sb $P/s5_nlf2depth.sbatch $SEQ) || exit 1;;
    render)    a=$(sb $TP/dists_h2o.sbatch $SEQ) && b=$(sb $TP/render_h5.sbatch $SEQ) || exit 1; ids="$a $b";;
    verify)    ids=$(sb $P/s9_verify.sbatch $SEQ) || exit 1;;
    *) log "  unknown stage $st"; exit 1;;
  esac
  log "  $st submitted: $ids"
  wait_ok $ids && log "  $st OK" || { log "=== fix $SEQ STOPPED at $st"; exit 1; }
done
log "=== fix $SEQ DONE"
