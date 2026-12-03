#!/bin/bash
#SBATCH -J p1_prep
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/%x_%j.out
# CPU: extract this sequence from the date tars, pack masks to h5, link color/time into unidepth/.
SEQ=$1; source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh; step_start
DATE=$(echo $SEQ | cut -d_ -f1); SUB=$(echo $SEQ | cut -d_ -f2); d=$(echo $DATE | tr A-Z a-z)
case $DATE in Date01|Date02) MT=masks-date01-02.tar;; Date07) MT=masks-date07.tar;; *) MT=masks-date04-06.tar;; esac
DT=${d}_depth.tar; [ $DATE = Date07 ] && { case $SUB in Sub08) DT=date07_depth_sub8.tar;; *) DT=date07_depth_sub4-5.tar;; esac; }
mkdir -p $TD/videos $TD/masks_raw $TD/masks_h5 $TD/unidepth
for f in ${d}_color.tar ${d}_time.tar $DT; do s=$(date +%s); tar -xf $TD/download/$f -C $TD/videos --wildcards "$SEQ.*"; echo "$f exit=$? $(( $(date +%s)-s ))s"; done
s=$(date +%s); tar -xf $TD/download/$MT -C $TD/masks_raw --wildcards "$SEQ/*"; echo "$MT exit=$? $(( $(date +%s)-s ))s"
NV=$(ls $TD/videos | grep -c "^$SEQ\.[0-3]\.\(color.mp4\|depth-reg.mp4\|time.json\)$"); NM=$(ls $TD/masks_raw/$SEQ 2>/dev/null | wc -l)
echo "videos files=$NV (expect 12), raw masks=$NM"
run_sif my "for k in 0 1 2 3; do python prep/pack_behave_masks.py --masks_raw_dir \$T/masks_raw/$SEQ --kid \$k --masks_root \$T/masks_h5 2>&1 | grep -v -i warn | tail -2; done"
for k in 0 1 2 3; do for x in color.mp4 time.json; do [ -e $TD/unidepth/$SEQ.$k.$x ] || ln -s ../videos/$SEQ.$k.$x $TD/unidepth/$SEQ.$k.$x; done; done
NH=$(ls $TD/masks_h5 | grep -c "^${SEQ}_masks_k[0-3].h5$"); echo "masks_h5 files=$NH (expect 4)"
[ "$NV" = 12 ] && [ "$NH" = 4 ]; step_end $?
