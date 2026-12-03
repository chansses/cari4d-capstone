#!/bin/bash
# Wait for a checkpoint newer than the one present at start (whichever cari4d_train job is running saves it - unlike
# switch_to_v5.sh, which switched immediately because the job id it watched had already OOM-died), wait until its size is
# stable 2 min, cancel the whole cari4d_train chain (pending first so afternotok does not fire), launch the v6 chain.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; CK=/data/chanse0727/cari4d_train/cari4d-behave56
last=$(ls $CK/step*.pth | sort | tail -1); echo "$(date) latest ckpt now: $last, waiting for the next one"
while :; do new=$(ls $CK/step*.pth | sort | tail -1); [ "$new" != "$last" ] && break; sleep 60; done
s0=-1; s=$(stat -c %s $new); while [ $s != $s0 ]; do s0=$s; sleep 120; s=$(stat -c %s $new); done
echo "$(date) ckpt: $(ls -l $new)"
scancel $(squeue -h -u $USER -n cari4d_train -t PENDING -o %i) 2>/dev/null; sleep 5
scancel $(squeue -h -u $USER -n cari4d_train -t RUNNING -o %i) 2>/dev/null
while squeue -h -u $USER -n cari4d_train | grep -q .; do sleep 10; done
squeue -u $USER -o "%.10i %.14j %.9T %R"
$D/launch_train_v6.sh 125000
