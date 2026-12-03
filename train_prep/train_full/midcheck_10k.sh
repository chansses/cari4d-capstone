#!/bin/bash
# At step 10k: wait for step010000.pth (size stable 2 min), pause training (cancel pending cari4d_train resumes first so
# afternotok does not fire, then the running one), run the 6-seq Step5 mid-check on 3 GPUs (2 seqs each) + eval on 1 GPU,
# then relaunch the training chain with the newest launcher (v5 if switched, else v4) from step010000.
D=/ceph_data/chanse0727/slurm_logs/train_prep/train_full; M=/ceph_data/chanse0727/repos/CARI4D/experiments/midcheck
C=/data/chanse0727/cari4d_train/cari4d-behave56/step010000.pth
until [ -f $C ]; do sleep 300; done
s0=-1; s=$(stat -c %s $C); while [ $s != $s0 ]; do s0=$s; sleep 120; s=$(stat -c %s $C); done
echo "$(date) ckpt: $(ls -l $C)"
while pgrep -u $USER -x switch_to_v5.sh >/dev/null; do echo "waiting for switch_to_v5.sh"; sleep 300; done
scancel $(squeue -h -u $USER -n cari4d_train -t PENDING -o %i) 2>/dev/null; sleep 5
scancel $(squeue -h -u $USER -n cari4d_train -t RUNNING -o %i) 2>/dev/null
while squeue -h -u $USER -n cari4d_train | grep -q .; do sleep 10; done
echo "$(date) training paused"
a=$(sbatch --parsable $M/midcheck.sbatch step5 $C mid10k Date03_Sub03_chairblack_lift:2 Date03_Sub04_chairwood_lift:0)
b=$(sbatch --parsable $M/midcheck.sbatch step5 $C mid10k Date03_Sub03_tablesquare_lift:0 Date03_Sub04_monitor_move:2)
c=$(sbatch --parsable $M/midcheck.sbatch step5 $C mid10k Date03_Sub05_suitcase:2 Date03_Sub05_yogamat:2)
e=$(sbatch --parsable --dependency=afterany:$a:$b:$c $M/midcheck.sbatch eval $C mid10k)
echo "$(date) midcheck step5=$a,$b,$c eval=$e"
while squeue -h -j $a,$b,$c,$e 2>/dev/null | grep -q .; do sleep 60; done
sacct -j $a,$b,$c,$e -X -o JobID,State,Elapsed
grep -q 'v5 SCHED' $D/logs/switch_to_v5.log 2>/dev/null && L=$D/launch_train_v5.sh || L=$D/launch_train_v4.sh
echo "$(date) relaunch with $L"; $L 125000
