#!/bin/bash
# Like fix_seq.sh plus FP stages. Usage: fix_seq_v3.sh <SEQ> <stage...> (v4: FP via fp_cam_v4.sbatch / wrap3)
#   stages: fp:<cams> (e.g. fp:3 or fp:2-3, uses fp_cam_v4.sbatch) | merge | nlf2depth | render | verify     log: fix.log
TP=/ceph_data/chanse0727/slurm_logs/train_prep; P=$TP/pipeline; LOG=$TP/logs/pipeline/fix.log
log() { echo "$(date +%F_%T) $*" >> $LOG; }
sb() { local id n=0
  until id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@" 2>>$LOG.err) && [ -n "$id" ]; do
    n=$((n+1)); [ $n -ge 360 ] && { log "  sbatch failed 360 times: $*"; return 1; }; sleep 120; done; echo $id; }
wait_ok() { local ids=$(IFS=,; echo "$*")
  while [ -n "$(squeue -h -j $ids 2>/dev/null)" ]; do sleep 60; done; sleep 5
  local bad=$(sacct -n -X -P -j $ids -o JobID,State | grep -v '|COMPLETED$')
  [ -z "$bad" ] && return 0; log "  FAILED: $(echo $bad | tr '\n' ' ')"; return 1; }
SEQ=$1; shift; cd $TP; log "=== fix_v4 $SEQ: $* (pid $$)"
for st in "$@"; do
  case $st in
    fp:*)      ids=$(sb --array=${st#fp:} $TP/fp_cam_v4.sbatch $SEQ) || exit 1;;
    merge)     ids=$(sb $TP/merge_fp.sbatch $SEQ) || exit 1;;
    nlf2depth) ids=$(sb $P/s5_nlf2depth.sbatch $SEQ) || exit 1;;
    render)    a=$(sb $TP/dists_h2o.sbatch $SEQ) && b=$(sb $TP/render_h5.sbatch $SEQ) || exit 1; ids="$a $b";;
    verify)    ids=$(sb $P/s9_verify.sbatch $SEQ) || exit 1;;
    *) log "  unknown stage $st"; exit 1;;
  esac
  log "  $st submitted: $ids"
  wait_ok $ids && log "  $st OK" || { log "=== fix_v4 $SEQ STOPPED at $st"; exit 1; }
done
log "=== fix_v4 $SEQ DONE"
