#!/bin/bash
#SBATCH -J clean_tmp
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/clean_tmp_%N_%j.out
# Remove MY leftover files directly under this node's /tmp (FoundationPose wrote /tmp/<uuid>.obj/.mtl/.png and
# never deleted them; old pipeline logs too). Only files owned by me, top level only, older than 6 hours.
echo "node $(hostname) before: $(df -h /tmp | tail -1)"
F=$(find /tmp -maxdepth 1 -user $USER -type f -mmin +360 2>/dev/null)
echo "my old files: $(echo "$F" | grep -c .) , size $(echo "$F" | grep . | xargs -r du -ch 2>/dev/null | tail -1 | cut -f1)"
echo "$F" | grep . | xargs -r rm -f
echo "node $(hostname) after:  $(df -h /tmp | tail -1)"
