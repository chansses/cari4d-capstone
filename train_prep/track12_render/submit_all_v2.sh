#!/bin/bash
# Master-side submitter (sleep/squeue/sbatch only, no compute): render_h5_track12.sbatch for each SEQ,
# keeping at most MAXQ of my jobs in the queue (QOS: 4 GPUs, MaxSubmitPU=8). Skips SEQs with status/{SEQ}.ok,
# retries a failed SEQ once. Run: nohup setsid bash submit_all_v2.sh <seq_list.txt> [SEQ:JOB ...] > logs/submit_v2.log 2>&1 &
# v2: aurora sbatch prints 'sbatch: AURORA: Job submitted' besides the id -> take the numeric line; SEQ:JOB args adopt already-submitted jobs.
W=/ceph_data/chanse0727/slurm_logs/train_prep/track12_render
LIST=$1; MAXQ=${MAXQ:-4}
[ -f "$LIST" ] || { echo "usage: submit_all_v2.sh <seq_list.txt> [SEQ:JOB ...]"; exit 2; }
log() { echo "$(date +%F_%T) $*"; }
nq() { squeue -h -u chanse0727 | wc -l; }
declare -A JOB TRY
for a in "${@:2}"; do JOB[${a%%:*}]=${a##*:}; TRY[${a%%:*}]=1; done
mapfile -t SEQS < <(grep -v '^\s*$' $LIST)
log "start ${#SEQS[@]} seqs, MAXQ=$MAXQ, pid $$, adopted: ${*:2}"
while :; do
  pending=0
  for S in "${SEQS[@]}"; do
    [ -f $W/status/$S.ok ] && continue
    j=${JOB[$S]}
    if [ -n "$j" ] && squeue -h -j $j 2>/dev/null | grep -q .; then pending=1; continue; fi   # still queued/running
    if [ -n "$j" ]; then   # finished but no .ok
      log "FAIL $S job $j (try ${TRY[$S]})"; unset JOB[$S]
      [ "${TRY[$S]}" -ge 2 ] && continue
    fi
    [ -n "${TRY[$S]}" ] && [ "${TRY[$S]}" -ge 2 ] && continue
    pending=1
    [ $(nq) -ge $MAXQ ] && continue
    out=$(sbatch --parsable $W/render_h5_track12.sbatch $S 2>&1)
    jid=$(echo "$out" | grep -oE '^[0-9]+' | tail -1)
    if [ -n "$jid" ]; then out=$jid; JOB[$S]=$out; TRY[$S]=$(( ${TRY[$S]:-0} + 1 )); log "submit $S job $out (try ${TRY[$S]})"
    else log "sbatch refused for $S: $out"; break; fi
  done
  nok=$(for S in "${SEQS[@]}"; do [ -f $W/status/$S.ok ] && echo; done | wc -l)
  [ $pending = 0 ] && { log "ALL DONE ok=$nok/${#SEQS[@]}"; for S in "${SEQS[@]}"; do [ -f $W/status/$S.ok ] || log "  NOT OK: $S"; done; exit 0; }
  sleep 120
done
