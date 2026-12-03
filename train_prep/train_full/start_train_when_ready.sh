#!/bin/bash
# Session-independent: wait for the preprocessing runner (pid given) to exit, run check_data.sbatch (56/56 seqs readable),
# and only if it prints "RESULT ALL OK" submit training via launch_train.sh <SCHED_STEPS>. Only ps/squeue/sleep/grep here.
# Usage: nohup setsid start_train_when_ready.sh <RUNNER_PID> <SCHED_STEPS> > logs/start_train.nohup 2>&1 < /dev/null &
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; L=$D/logs/start_train.log
RUNNER=$1; STEPS=$2
log() { echo "$(date +%F_%T) $*" >> $L; }
log "watcher start (pid $$): runner=$RUNNER SCHED_STEPS=$STEPS"
while kill -0 $RUNNER 2>/dev/null; do sleep 120; done
log "runner $RUNNER exited -> submitting check_data"
c=$(sbatch --parsable $D/check_data.sbatch) || { log "check_data sbatch failed"; exit 1; }
log "check_data job $c"
while [ -n "$(squeue -h -j $c 2>/dev/null)" ]; do sleep 60; done; sleep 10
grep -E "^DATASET|^MISSING|^GETITEM|^VAL|^RESULT" $D/logs/check_data_$c.out >> $L
if grep -q "RESULT ALL OK" $D/logs/check_data_$c.out; then
  log "data OK -> launch_train.sh $STEPS"
  $D/launch_train.sh $STEPS >> $L 2>&1 && log "training submitted" || log "launch_train.sh FAILED"
else
  log "data check NOT OK -> training NOT submitted"
fi
