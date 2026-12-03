#!/bin/bash
# Wait until v3 resume job 112695 has saved step000800.pth (size stable 2 min), then cancel the v3 chain
# (pending resumes first so afternotok does not fire) and launch the v4 chain from that checkpoint.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; C=/data/chanse0727/cari4d_train/cari4d-behave56/step000800.pth
until [ -f $C ]; do squeue -h -j 112695 | grep -q . || { echo "$(date) 112695 ended before step 800"; break; }; sleep 60; done
if [ -f $C ]; then s0=-1; s=$(stat -c %s $C); while [ $s != $s0 ]; do s0=$s; sleep 120; s=$(stat -c %s $C); done; fi
echo "$(date) ckpt: $(ls -l $C 2>&1)"
scancel 112697 112696; sleep 5; scancel 112695; while squeue -h -j 112695 | grep -q .; do sleep 10; done
squeue -u $USER -o "%.10i %.14j %.9T %R"
$D/launch_train_v4.sh 125000
