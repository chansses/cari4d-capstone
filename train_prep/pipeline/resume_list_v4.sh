#!/bin/bash
# Like resume_list.sh but uses run_pipeline_v4.sh and accepts SEQ:STAGE[:WAITJOB] (wait for an already-submitted job first).
P=/ceph_data/chanse0727/slurm_logs/train_prep/pipeline; LOG=/ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/resume.log
echo "$(date +%F_%T) resume_v4 start (pid $$): $*" >> $LOG
for e in "$@"; do
  IFS=: read SEQ ST WJ <<< "$e"
  echo "$(date +%F_%T) === $SEQ from $ST ${WJ:+(after job $WJ)}" >> $LOG
  $P/run_pipeline_v4.sh ${WJ:+--wait $WJ} --from $ST $SEQ
  echo "$(date +%F_%T)   -> $(grep -E "=== $SEQ (DONE|STOPPED)" /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/runner_$SEQ.log | tail -1 | cut -d' ' -f2-)" >> $LOG
done
echo "$(date +%F_%T) resume_v4 end" >> $LOG
