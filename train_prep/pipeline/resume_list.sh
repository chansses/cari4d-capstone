#!/bin/bash
# Resume stopped sequences one after another with runner v3, each from its own stage (one extra pipeline stream).
# Usage: resume_list.sh SEQ:STAGE [SEQ:STAGE ...]   STAGE = prep|depth|nlf2depth|fp|fp2|merge|render
# Each entry gets its own runner log (logs/pipeline/runner_<SEQ>.log); summary in logs/pipeline/resume.log
P=/ceph_data/chanse0727/slurm_logs/train_prep/pipeline; LOG=/ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/resume.log
echo "$(date +%F_%T) resume start (pid $$): $*" >> $LOG
for e in "$@"; do
  SEQ=${e%%:*}; ST=${e##*:}
  echo "$(date +%F_%T) === $SEQ from $ST" >> $LOG
  $P/run_pipeline_v3.sh --from $ST $SEQ
  echo "$(date +%F_%T)   -> $(grep -E "=== $SEQ (DONE|STOPPED)" /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/runner_$SEQ.log | tail -1 | cut -d' ' -f2-)" >> $LOG
done
echo "$(date +%F_%T) resume end" >> $LOG
