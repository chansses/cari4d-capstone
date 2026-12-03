#!/bin/bash
# Wait for the 3 reorder_all jobs (112840-112842); if all 56 reordered h5 are present, verified and no FAIL, wait for the
# next checkpoint the running v4 job (112827) saves (size stable 2 min), cancel the v4 chain (pending resumes first so
# afternotok does not fire) and launch the v5 chain (render_root -> render_reordered) from that checkpoint.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; O=/data/chanse0727/cari4d_train/render_reordered
CK=/data/chanse0727/cari4d_train/cari4d-behave56; TR=112827; RES="112828 112829 112830"
while squeue -h -j 112840,112841,112842 2>/dev/null | grep -q .; do sleep 120; done
n=$(ls $O/*_render.h5 | wc -l); ntmp=$(ls $O | grep -c '\.tmp$'); nok=$(cat $D/logs/reorder_all_1128{40,41,42}.out | grep -c 'verified identical')
nfail=$(cat $D/logs/reorder_all_1128{40,41,42}.out | grep -c 'FAIL\|Error\|CANCELLED')
echo "$(date) reorder done: files=$n tmp=$ntmp verified=$nok(+1 test) fail=$nfail"
[ $n -eq 56 ] && [ $ntmp -eq 0 ] && [ $nok -eq 55 ] && [ $nfail -eq 0 ] || { echo "NOT switching: reorder incomplete"; exit 1; }
last=$(ls $CK/step*.pth | sort | tail -1); echo "latest ckpt now: $last, waiting for the next one"
while :; do new=$(ls $CK/step*.pth | sort | tail -1); [ "$new" != "$last" ] && break
  squeue -h -j $TR | grep -q . || { echo "$(date) v4 $TR not running"; break; }; sleep 60; done
s0=-1; s=$(stat -c %s $new); while [ $s != $s0 ]; do s0=$s; sleep 120; s=$(stat -c %s $new); done
echo "$(date) ckpt: $(ls -l $new)"
scancel $RES; sleep 5; scancel $TR; while squeue -h -j $TR | grep -q .; do sleep 10; done
squeue -u $USER -o "%.10i %.14j %.9T %R"
$D/launch_train_v5.sh 125000
