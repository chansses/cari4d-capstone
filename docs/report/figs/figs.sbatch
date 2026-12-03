#!/bin/bash
#SBATCH -J reportfigs
#SBATCH -p batch_ugrad
#SBATCH -q qos_chanse0727_2026_2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o /ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/4170f458-f981-4771-b089-1bb0bf22340f/scratchpad/report/figs/figs_%j.out
singularity exec --bind /ceph_data/chanse0727:/ceph_data/chanse0727 /ceph_data/chanse0727/cari4d.sif bash -c "source /opt/conda/etc/profile.d/conda.sh && conda activate my && python /ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/4170f458-f981-4771-b089-1bb0bf22340f/scratchpad/report/figs/make_figs.py /ceph_data/chanse0727/claude_tmp/claude-20483/-ceph-data-chanse0727/4170f458-f981-4771-b089-1bb0bf22340f/scratchpad/report/figs"
