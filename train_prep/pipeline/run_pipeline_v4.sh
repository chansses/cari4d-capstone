#!/bin/bash
# Runs the training-data pipeline for sequences one after another, submitting one stage group at a time
# (QOS: max 8 queued jobs per user, FP array tasks count individually). Only sbatch/squeue/sacct + sleep: no compute.
# v4: sbatch retry limit 30 -> 360 tries (12h); with 5 job streams sharing the 8-job queue a 2-task FP array waited >1h (10/6 20:59).
# v3: adds --from fp2 (k0-1 already done -> start at the k2-3 wave). Intermediates kept unless --clean (user choice 10/6: keep them).
# v2: FP submitted as two 2-camera waves (v1 queued a 4-task array and blocked other runners at the 8-job limit).
# Usage: run_pipeline_v2.sh [--clean] [--wait JOBID] [--from prep|depth|nlf2depth|fp|fp2|merge|render] SEQ1 [SEQ2 ...]
#   --from merge: FP already done for the first SEQ (e.g. after --wait on its FP array) -> merge, then render
#   --clean: after a sequence passes verify, delete its intermediates (unidepth, unidepth-aligned, videos, masks_h5, masks_raw)
#   --wait: first wait for an already-submitted job (must COMPLETE), --from: start stage for the first SEQ only.
TP=/ceph_data/chanse0727/slurm_logs/train_prep; P=$TP/pipeline
# Several runners may run at once (one per sequence, <=2 GPUs each); each queues <=4 jobs so two fit the 8-job limit.
sb() {  # sbatch with retry (e.g. QOSMaxSubmitJobPerUserLimit); prints job id
  local id n=0
  until id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@" 2>>$LOG.err) && [ -n "$id" ]; do
    n=$((n+1)); [ $n -ge 360 ] && { log "  sbatch failed 360 times (12h): $*"; return 1; }; sleep 120
  done; echo $id
}
log() { echo "$(date +%F_%T) $*" >> $LOG; }
wait_ok() {  # wait until all given job ids left the queue, then require every (array) task COMPLETED
  local ids=$(IFS=,; echo "$*")
  while [ -n "$(squeue -h -j $ids 2>/dev/null)" ]; do sleep 60; done
  sleep 5
  local bad=$(sacct -n -X -P -j $ids -o JobID,State | grep -v '|COMPLETED$')
  [ -z "$bad" ] && return 0
  log "  FAILED/not completed: $(echo $bad | tr '\n' ' ')"; return 1
}
WAIT=""; FROM=prep
CLEAN=0
while [ "${1:0:2}" = "--" ]; do case $1 in --wait) WAIT=$2; shift 2;; --from) FROM=$2; shift 2;; --clean) CLEAN=1; shift;; esac; done
LOG=$TP/logs/pipeline/runner_$1.log
cd $TP
log "runner start (pid $$): wait=$WAIT from=$FROM seqs=$*"
if [ -n "$WAIT" ]; then log "waiting for job $WAIT"; wait_ok $WAIT || { log "$1: earlier stage failed -> skip"; shift; FROM=prep; }; fi
for SEQ in "$@"; do
  log "=== $SEQ (from $FROM)"; ok=1; t0=$(date +%s)
  for st in prep depth nlf2depth fp render; do
    [ $ok = 1 ] || break
    case $FROM in depth) [ $st = prep ] && continue;; nlf2depth) [[ $st =~ ^(prep|depth)$ ]] && continue;;
                  fp|fp2|merge) [[ $st =~ ^(prep|depth|nlf2depth)$ ]] && continue;; render) [ $st != render ] && continue;; esac
    case $st in
      prep)      a=$(sb $P/s1_prep.sbatch $SEQ) || { ok=0; break; }; ids="$a";;
      depth)     a=$(sb $P/s2_unidepth.sbatch $SEQ) && b=$(sb $P/s4_nlf.sbatch $SEQ) && c=$(sb --dependency=afterok:$a $P/s3_align.sbatch $SEQ) || { ok=0; break; }; ids="$a $b $c";;
      nlf2depth) a=$(sb $P/s5_nlf2depth.sbatch $SEQ) || { ok=0; break; }; ids="$a";;
      fp)        # cameras in two waves of 2 (each runner queues <=2 FP jobs, so 3 runners fit the 8-job limit)
                 if [ "$FROM" != merge ]; then
                   if [ "$FROM" != fp2 ]; then a=$(sb --array=0-1 $TP/fp_cam.sbatch $SEQ) || { ok=0; break; }; log "  fp k0-1 submitted: $a"; wait_ok $a || { ok=0; break; }; fi
                   a=$(sb --array=2-3 $TP/fp_cam.sbatch $SEQ) || { ok=0; break; }; log "  fp k2-3 submitted: $a"; wait_ok $a || { ok=0; break; }
                 fi
                 b=$(sb $TP/merge_fp.sbatch $SEQ) || { ok=0; break; }; ids="$b"; st=merge;;
      render)    a=$(sb $TP/dists_h2o.sbatch $SEQ) && b=$(sb $TP/render_h5.sbatch $SEQ) && c=$(sb --dependency=afterok:$a:$b $P/s9_verify.sbatch $SEQ) || { ok=0; break; }; ids="$a $b $c";;
    esac
    log "  $st submitted: $ids"
    wait_ok $ids && log "  $st OK" || ok=0
  done
  FROM=prep
  if [ $ok = 1 ] && [ "$CLEAN" = 1 ]; then  # verify passed (render key count OK) -> keep only training inputs
    TD=/data/chanse0727/ceph_moved/CARI4D_data/behave_train_fresh
    rm -rf $TD/unidepth/$SEQ.* $TD/unidepth-aligned/$SEQ.* $TD/videos/$SEQ.* $TD/masks_h5/${SEQ}_masks_k*.h5 $TD/masks_raw/$SEQ
    log "  cleaned intermediates; kept render $(du -ch $TD/render/${SEQ}_* | tail -1 | cut -f1)"
  fi
  [ $ok = 1 ] && log "=== $SEQ DONE in $(( ($(date +%s)-t0)/60 )) min" || log "=== $SEQ STOPPED (see step logs in logs/pipeline/)"
done
log "runner end"
