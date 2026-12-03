#!/bin/bash
# Session-independent: wait until all pipeline streams (runner v4, resume_list_v4, fix_seq) have exited, then start
# restore_intermediates.sh for the 5 sequences whose intermediates were deleted (user-approved 10/6). Only ps + sleep.
P=/ceph_data/chanse0727/slurm_logs/train_prep/pipeline; L=/ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline
echo "$(date +%F_%T) watcher start (pid $$)" >> $L/restore_watcher.log
while ps -eo cmd | grep -qE '^/bin/bash .*([r]un_pipeline_v4.sh|[r]esume_list_v4.sh|[f]ix_seq.sh)'; do sleep 300; done
if [ -e $L/restore.log ]; then echo "$(date +%F_%T) restore.log exists -> not starting again" >> $L/restore_watcher.log; exit 0; fi
echo "$(date +%F_%T) all streams finished -> starting restore" >> $L/restore_watcher.log
nohup setsid $P/restore_intermediates.sh Date01_Sub01_backpack_back Date02_Sub02_boxlarge_hand Date07_Sub04_chairblack_lift Date02_Sub02_backpack_hand Date05_Sub06_backpack_twohand > $L/restore.nohup 2>&1 < /dev/null &
